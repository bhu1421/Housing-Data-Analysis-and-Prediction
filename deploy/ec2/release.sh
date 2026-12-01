#!/usr/bin/env bash
set -euo pipefail

region=$1
registry=$2
tag=$3
app_dir=${HOUSING_APP_DIR:-/home/ubuntu/housing-app}
api_image="$registry/housing-api:$tag"
ui_image="$registry/housing-streamlit:$tag"
services=(housing-api housing-ui)

for artifact in \
    data/processed/cleaning_holdout.csv data/raw/usmetros.csv \
    models/xgb_best_model.pkl models/freq_encoder.pkl models/target_encoder.pkl; do
    if [[ ! -s "$app_dir/$artifact" ]]; then
        echo "Missing deployment artifact: $app_dir/$artifact" >&2
        exit 1
    fi
done

exec 9>"$app_dir/.release.lock"
flock -n 9

for service in "${services[@]}"; do
    if docker container inspect "$service-previous" >/dev/null 2>&1; then
        echo "Found $service-previous. Check the previous rollout before retrying." >&2
        exit 1
    fi
done

mkdir -p "$app_dir/data/predictions"
docker network inspect housing-net >/dev/null 2>&1 || docker network create housing-net

# Pull both images before changing either service.
(
    export DOCKER_CONFIG
    DOCKER_CONFIG=$(mktemp -d)
    trap 'rm -rf -- "$DOCKER_CONFIG"' EXIT
    aws ecr get-login-password --region "$region" |
        docker login --username AWS --password-stdin "$registry"
    docker pull "$api_image"
    docker pull "$ui_image"
)

previous=()
replacements=()
rollback() {
    local status=$?
    if (( status == 0 )); then
        return
    fi
    echo "Rollout failed. Restoring previous containers." >&2
    local service
    for service in "${replacements[@]}"; do
        docker rm -f "$service" || true
    done
    for service in "${previous[@]}"; do
        if ! docker rename "$service-previous" "$service" || ! docker start "$service"; then
            echo "Could not restore $service. Check the containers on EC2." >&2
        fi
    done
}
trap rollback EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for service in "${services[@]}"; do
    if docker container inspect "$service" >/dev/null 2>&1; then
        docker rename "$service" "$service-previous"
        previous+=("$service")
        docker stop "$service-previous"
    fi
done

holdout_mount="type=bind,source=$app_dir/data/processed/cleaning_holdout.csv,target=/app/data/processed/cleaning_holdout.csv,readonly"
replacements+=(housing-api)
docker run -d --name housing-api --network housing-net --restart unless-stopped \
    --mount "$holdout_mount" \
    --mount "type=bind,source=$app_dir/data/raw/usmetros.csv,target=/app/data/raw/usmetros.csv,readonly" \
    --mount "type=bind,source=$app_dir/models,target=/app/models,readonly" \
    --mount "type=bind,source=$app_dir/data/predictions,target=/app/data/predictions" \
    "$api_image"

replacements+=(housing-ui)
docker run -d --name housing-ui --network housing-net --restart unless-stopped \
    -p 127.0.0.1:8501:8501 -e API_URL=http://housing-api:8000/predict \
    --mount "$holdout_mount" \
    "$ui_image"

for attempt in {1..30}; do
    if docker exec housing-ui python -c '
import json
from urllib.request import urlopen

api = urlopen("http://housing-api:8000/health", timeout=5)
assert json.load(api)["status"] == "healthy"
ui = urlopen("http://127.0.0.1:8501/dashboard/_stcore/health", timeout=5)
assert ui.status == 200
' >/dev/null 2>&1; then
        trap - EXIT INT TERM
        for service in "${previous[@]}"; do
            docker rm "$service-previous" || echo "Could not remove backup $service-previous" >&2
        done
        echo "EC2 deployment is healthy: $tag"
        exit 0
    fi
    sleep 3
done

docker logs --tail 20 housing-api >&2 || true
docker logs --tail 20 housing-ui >&2 || true
exit 1
