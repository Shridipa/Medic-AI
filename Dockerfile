# Dockerfile for Medic AI

FROM pytorch/pytorch:2.1.0-cuda11.8-runtime-ubuntu22.04

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create directories
RUN mkdir -p datasets models/checkpoints logs outputs results visualizations

# Expose ports
EXPOSE 8000 8501

# Default command
CMD ["sh", "-c", "python backend/main.py & streamlit run frontend/app.py"]
