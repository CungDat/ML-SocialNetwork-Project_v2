# Build từ gốc repo: docker compose build. Mô hình và file hiệu chỉnh được mount lúc chạy, không nằm trong image.
FROM python:3.12.10-slim

ENV PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt requirements-service.txt ./
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements-service.txt

COPY src ./src
COPY services ./services
COPY configs ./configs

RUN useradd --create-home --uid 10001 app && mkdir -p /app/var /app/models /app/results && chown app /app/var
USER app

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "services.moderation.app:create_default_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
