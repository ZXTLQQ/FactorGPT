FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY requirements.lock.txt ./
COPY src ./src
COPY config.yaml ./config.yaml
RUN pip install --upgrade pip && pip install -r requirements.lock.txt && pip install --no-deps .

RUN useradd --create-home --uid 10001 research && mkdir -p /app/runs && chown -R research:research /app
USER research

CMD ["factorgpt", "demo", "--config", "/app/config.yaml", "--output", "/app/runs"]
