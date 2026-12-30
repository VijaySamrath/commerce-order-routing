# Stage 1: train the model inside the image so it is reproducible.
FROM python:3.12-slim AS build
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY routing/ routing/
COPY static/ static/
COPY train.py route.py api.py test_api.py ./
RUN python train.py && python -m pytest -q test_api.py

# Stage 2: serve. No training data, no tests, non-root user.
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 10001 app
COPY --from=build /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=build /usr/local/bin/uvicorn /usr/local/bin/uvicorn
COPY --from=build /app/routing/ routing/
COPY --from=build /app/static/ static/
COPY --from=build /app/route.py /app/api.py ./
COPY --from=build /app/artifacts/late_model.json /app/artifacts/metrics.json artifacts/
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s CMD curl -sf http://localhost:8000/healthz || exit 1
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
