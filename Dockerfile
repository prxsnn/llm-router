FROM python:3.13-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml constraints.txt ./
COPY src ./src
RUN pip install --no-cache-dir -c constraints.txt -e .
COPY config.yaml ./
COPY models ./models

RUN useradd --create-home app && mkdir /state && chown app /state
USER app
ENV OMP_NUM_THREADS=1 TRACE_DB=/state/traces.db PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "exec uvicorn llm_router.gateway.app:create_app --factory --host 0.0.0.0 --port $PORT"]
