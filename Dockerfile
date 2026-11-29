# Single-container image for the demo/deployment tier (blueprint Phase 11 /
# Module "Deployment"). Deliberately NOT multi-stage or distroless-minimal -
# clarity over size for an academic deliverable someone else needs to read.
FROM python:3.12-slim

# tesseract-ocr is a SYSTEM package - the pytesseract PYTHON package alone
# is just a wrapper around this binary and does nothing without it.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/media /app/staticfiles

ENV PYTHONUNBUFFERED=1 \
    DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1,0.0.0.0

EXPOSE 8000

# Collect static files at build time; migrate happens at container start
# (docker-compose.yml's `command`) since it needs the DB to be reachable,
# not just built.
RUN python manage.py collectstatic --noinput || true

CMD ["gunicorn", "knowledge_agent.wsgi:application", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "120"]
