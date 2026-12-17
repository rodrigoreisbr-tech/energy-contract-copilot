FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
COPY evals ./evals
RUN pip install --no-cache-dir .

# The index lives in /app/data (mount a volume to keep it between runs).
VOLUME ["/app/data"]
ENV COPILOT_DATA_DIR=/app/data

ENTRYPOINT ["copilot"]
CMD ["--help"]
