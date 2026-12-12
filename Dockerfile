FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

ARG MODEL_VERSION=v1
ENV MODEL_VERSION=${MODEL_VERSION}

COPY main.py serve_model.py ./
COPY artifacts/ci-log-assistant-${MODEL_VERSION}.joblib ./artifacts/

USER 10001:10001
EXPOSE 8001
CMD ["python", "-m", "uvicorn", "serve_model:app", "--host", "0.0.0.0", "--port", "8001"]
