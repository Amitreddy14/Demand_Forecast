# syntax=docker/dockerfile:1
# Northfield forecast service: ONE image, run as several containers (api, batch, space).
# The image holds code and libraries only; model bundles and data come from the registry
# (northfield.ops.registry) or from mounted volumes, so a new model never needs a rebuild.

# ---- build stage: compile wheels with the build tools, which the runtime image never gets ----
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY pyproject.toml ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels ".[serve]" "huggingface_hub>=0.24"

# ---- runtime stage ----
FROM python:3.12-slim AS runtime
LABEL org.opencontainers.image.title="northfield-forecast" \
      org.opencontainers.image.description="Promotion-aware demand forecasting API for Northfield Retail"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NORTHFIELD_HOME=/app \
    NORTHFIELD_BUNDLE=/app/var/artifacts/lgbm_v4_final \
    NORTHFIELD_FORECASTS=/app/var/artifacts/forecasts \
    NORTHFIELD_PANEL=/app/var/panel/weekly_panel_final.parquet \
    PORT=7860
# libgomp1: the OpenMP runtime LightGBM needs
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /wheels /wheels
RUN pip install --no-index --find-links /wheels "northfield[serve]" huggingface_hub \
    && rm -rf /wheels
# uid 1000: what Hugging Face Spaces runs as; never root
RUN useradd --create-home --uid 1000 app && mkdir -p /app/var && chown -R app:app /app
WORKDIR /app
COPY --chown=app:app scripts/forecast_batch.py ./scripts/
COPY --chown=app:app docker/entrypoint.sh /usr/local/bin/northfield
RUN sed -i 's/\r$//' /usr/local/bin/northfield && chmod 0755 /usr/local/bin/northfield
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"7860\")}/health', timeout=4)" || exit 1
ENTRYPOINT ["northfield"]
CMD ["space"]
