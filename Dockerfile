FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ANONYMIZED_TELEMETRY=False \
    CHROMA_PERSIST_DIR=/app/.chroma \
    HOME=/home/appuser

WORKDIR /app

COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/.chroma \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser api.py config.py state.py rag_workflow.py document_processor.py multimodal_loader.py document_loader.py utils.py ./
COPY --chown=appuser:appuser chains ./chains

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()" || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
