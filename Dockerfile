FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer-cached)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Hugging Face Spaces uses port 7860
EXPOSE 7860

# Runtime env vars — set as Secrets in HF Spaces (do NOT hardcode values)
ENV API_BASE_URL=""
ENV MODEL_NAME=""
ENV HF_TOKEN=""

# Start server via the server package entry point
CMD ["python", "server/app.py", "--host", "0.0.0.0", "--port", "7860"]
