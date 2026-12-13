FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app:/app/service DATA_PATH=/app/data/phishing_websites.csv DATA_DIR=/data
WORKDIR /app/service
COPY services/coordinator/requirements.txt .
RUN pip install -r requirements.txt
COPY libs/flcore /app/flcore
COPY data/phishing_websites.csv /app/data/phishing_websites.csv
COPY services/coordinator/app/ /app/service/
RUN useradd --system --uid 10001 app && mkdir /data && chown app /data
USER app
# 8000 = control API (HTTP), 5000 = FL data plane (TCP). Neither is published to the host.
EXPOSE 8000 5000
# One worker on purpose: the coordinator holds the running session and the TCP port.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
