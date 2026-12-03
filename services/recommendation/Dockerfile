# Build từ gốc repo: docker compose --profile newsfeed build. Dữ liệu mô phỏng và mô hình được mount lúc chạy.
FROM python:3.12.10-slim

ENV PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# LightGBM cần thư viện OpenMP của hệ thống
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-service.txt requirements-newsfeed.txt ./
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements-service.txt -r requirements-newsfeed.txt

COPY src ./src
COPY services ./services
COPY configs ./configs

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8100
CMD ["python", "-m", "uvicorn", "services.recommendation.app:create_default_app", "--factory", "--host", "0.0.0.0", "--port", "8100"]
