FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY datasets ./datasets

RUN uv pip install --system --no-cache .

EXPOSE 8050

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8050/health', timeout=3)" || exit 1

CMD ["uvicorn", "dataforge_align.api:app", "--host", "0.0.0.0", "--port", "8050"]
