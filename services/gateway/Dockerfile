FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    WEB_DIR=/app/web
WORKDIR /app/service
COPY services/gateway/requirements.txt .
RUN pip install -r requirements.txt
COPY services/gateway/app/ /app/service/
COPY services/gateway/web/ /app/web/
RUN useradd --system --uid 10001 app
USER app
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
