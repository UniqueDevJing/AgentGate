FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGENTGATE_DB_PATH=/data/agentgate.db

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY suites ./suites
COPY datasets ./datasets

RUN pip install --no-cache-dir --only-binary :all: -r requirements.txt \
    && pip install --no-cache-dir --no-deps . \
    && useradd --create-home --uid 10001 agentgate \
    && mkdir -p /data \
    && chown -R agentgate:agentgate /app /data

USER agentgate

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "agentgate.api:app", "--host", "0.0.0.0", "--port", "8000"]
