FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

RUN pip install --no-cache-dir -e .

COPY scripts ./scripts

EXPOSE 8001

CMD ["uvicorn", "recsys.serving.app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8001"]
