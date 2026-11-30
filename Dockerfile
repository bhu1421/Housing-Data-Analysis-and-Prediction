# Use slim Python base image
FROM python:3.11-slim

# Set working directory inside container
WORKDIR /app

# Install dependencies before copying the application for better layer caching.
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose FastAPI default port
EXPOSE 8000

# Command to run API with Uvicorn
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
