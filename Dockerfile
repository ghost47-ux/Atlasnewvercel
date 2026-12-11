FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all application files
COPY . .

# Create cache directory for OHLCV data
RUN mkdir -p cache

# HF Docker spaces serve on port 7860
EXPOSE 7860

CMD ["python", "app.py"]
