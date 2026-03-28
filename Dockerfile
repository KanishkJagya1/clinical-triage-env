FROM python:3.11-slim

WORKDIR /app

# Copy project files
COPY . /app/clinical_triage_env/

# Install dependencies
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    pydantic \
    openai \
    openenv-core

# Set up paths
ENV PYTHONPATH="/app/clinical_triage_env:$PYTHONPATH"
WORKDIR /app/clinical_triage_env

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]