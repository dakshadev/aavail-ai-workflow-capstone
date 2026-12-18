# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AAVAIL_ENV=prod \
    AAVAIL_HOST=0.0.0.0 \
    AAVAIL_PORT=5000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Production artifacts live outside the image build context (volumes), but the
# directories exist so the first run can write to them.
RUN mkdir -p models logs data/cache reports

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)" || exit 1

CMD ["python", "-m", "aavail.api"]
