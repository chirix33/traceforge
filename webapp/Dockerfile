FROM node:24-slim AS page
WORKDIR /page
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.14-slim
WORKDIR /app/webapp
COPY backend/requirements.txt vendor/traceforge-1.0.0-py3-none-any.whl /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt /tmp/traceforge-1.0.0-py3-none-any.whl
COPY backend/tfapp backend/tfapp
COPY samples samples
COPY --from=page /page/dist frontend/dist
RUN useradd --system app && mkdir /data && chown app /data
USER app
ENV TF_DATA=/data TF_SECURE_COOKIE=1 TF_TRUST_PROXY=1 PORT=8100
# one process: jobs and run locks live in it
CMD ["sh", "-c", "exec uvicorn tfapp.main:app --app-dir backend --host 0.0.0.0 --port $PORT --workers 1"]
