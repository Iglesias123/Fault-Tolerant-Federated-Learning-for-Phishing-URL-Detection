FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app DATA_PATH=/app/data/phishing_websites.csv
WORKDIR /app/service
COPY services/fl-client/requirements.txt .
RUN pip install -r requirements.txt
COPY libs/flcore /app/flcore
COPY data/phishing_websites.csv /app/data/phishing_websites.csv
COPY services/fl-client/app/ /app/service/
RUN useradd --system --uid 10001 app
USER app
EXPOSE 8000
CMD ["python", "client.py"]
