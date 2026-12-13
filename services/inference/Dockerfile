FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app:/app/service MODEL_DIR=/data BOOTSTRAP_MODEL=/app/bootstrap_model.npz
WORKDIR /app/service
COPY services/inference/requirements.txt .
RUN pip install -r requirements.txt
COPY libs/flcore /app/flcore
# Build-time bootstrap: a centralized baseline so the checker works before the first FL session.
COPY data/phishing_websites.csv /tmp/phishing_websites.csv
RUN DATA_PATH=/tmp/phishing_websites.csv python -m flcore.bootstrap /app/bootstrap_model.npz && rm /tmp/phishing_websites.csv
COPY services/inference/app/ /app/service/
RUN useradd --system --uid 10001 app && mkdir /data && chown app /data
USER app
EXPOSE 8000
# Stateless: several replicas can share the /data volume.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
