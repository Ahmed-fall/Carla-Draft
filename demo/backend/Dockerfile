# DriveSPLIT demo API, replay mode: serves demo.db and the static images, CPU only, no internet needed.
#   docker build -t drivesplit-demo-api demo/backend
#   docker run -p 8000:8000 -v "$PWD/demo/data:/data" drivesplit-demo-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEMO_DB=/data/demo.db \
    DEMO_STATIC_DIR=/data/static \
    DEMO_MODE=replay \
    DEMO_SEED_FAKE=0

WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY contract ./contract
COPY seed_fake.py docker-entrypoint.sh ./
RUN chmod +x docker-entrypoint.sh \
    && useradd --create-home --uid 1000 demo \
    && mkdir -p /data/static && chown -R demo /data /srv
USER demo

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)"
ENTRYPOINT ["./docker-entrypoint.sh"]
