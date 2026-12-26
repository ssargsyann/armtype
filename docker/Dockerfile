# Use Python 3.11 on Debian so the remote runtime matches the project requirements.
FROM python:3.11-slim-bookworm

# Install only required system libraries for ML runtimes and HTTPS, then drop package indexes.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Stream job logs promptly and avoid storing temporary package downloads in the image.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Use the source mount root so remote functions can load the ArmType package.
WORKDIR /opt/armtype
