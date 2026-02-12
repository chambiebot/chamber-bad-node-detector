FROM python:3.12-slim

WORKDIR /app

# Install kubectl for remediation actions
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl" && \
    install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl && \
    rm kubectl && \
    apt-get purge -y curl && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY src/ src/

RUN pip install --no-cache-dir .

ENV CHECK_INTERVAL=30
ENV REMEDIATION_ENABLED=false
ENV DRY_RUN=true
ENV LOG_LEVEL=INFO

EXPOSE 8000

CMD ["uvicorn", "chamber_node_detector.api:app", "--host", "0.0.0.0", "--port", "8000"]
