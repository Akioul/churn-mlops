FROM python:3.8-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries 15 -r requirements-api.txt
COPY src/__init__.py src/__init__.py
COPY src/app.py src/app.py
COPY model/model.joblib model/model.joblib
ENV MODEL_VERSION=1.0
EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
