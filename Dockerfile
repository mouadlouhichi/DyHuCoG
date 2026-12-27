FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ libarchive-dev && rm -rf /var/lib/apt/lists/*
COPY reference/requirements-reference.txt /tmp/requirements-reference.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-reference.txt
WORKDIR /workspace
CMD ["python", "--version"]
