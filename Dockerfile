FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml constraints.txt README.md ./
COPY src ./src
RUN pip install --no-cache-dir -c constraints.txt .
RUN useradd --create-home gateway && mkdir /data && chown gateway /data
USER gateway
# Mount a folder at /data that holds gateway.yaml. The database is created beside it.
ENV GATEWAY_CONFIG=/data/gateway.yaml
EXPOSE 8000
HEALTHCHECK CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
CMD ["llm-gateway", "serve", "--host", "0.0.0.0"]
