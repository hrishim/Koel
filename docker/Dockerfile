FROM nvidia/cuda:12.1.1-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# System dependencies + Python 3.12
RUN apt-get update && \
    apt-get install -y software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y \
        python3.12 \
        python3.12-venv \
        python3.12-dev \
        sox \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged koel user
RUN useradd --system --create-home --uid 1000 --shell /bin/false koel

WORKDIR /opt/koel

# Copy project files
COPY pyproject.toml .
COPY koel/ koel/
COPY cli/ cli/

# Install into a venv (no-cache-dir keeps image size down)
RUN python3.12 -m venv .venv && \
    .venv/bin/pip install --upgrade pip --no-cache-dir && \
    .venv/bin/pip install ".[all]" --no-cache-dir

# Models are host-mounted — never baked into the image
RUN mkdir -p /models && chown koel:koel /models
VOLUME /models

RUN chown -R koel:koel /opt/koel

USER koel

EXPOSE 8880

ENV KOEL_MODELS_DIR=/models
ENV KOEL_HOST=0.0.0.0
ENV KOEL_PORT=8880

CMD ["/bin/sh", "-c", \
     "/opt/koel/.venv/bin/uvicorn koel.api.main:app --host ${KOEL_HOST} --port ${KOEL_PORT}"]
