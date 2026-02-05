FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3.10-dev \
    python3-pip \
    git \
    build-essential \
    pkg-config \
    libgl1 \
    libglu1-mesa \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    python3-opengl \
    xvfb \
    ffmpeg \
  && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/local/bin/python \
  && ln -sf /usr/bin/pip3 /usr/local/bin/pip

WORKDIR /workspace

RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
  && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu121 torch==2.2.2

COPY MAAC/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

RUN git clone https://github.com/openai/baselines.git /opt/baselines \
  && cd /opt/baselines \
  && git checkout 98257ef8c9bd23a24a330731ae54ed086d9ce4a7 \
  && pip install --no-cache-dir --no-deps -e .

COPY MAAC /workspace/MAAC
COPY multiagent-particle-envs /workspace/multiagent-particle-envs

RUN pip install --no-cache-dir --no-deps -e /workspace/multiagent-particle-envs

WORKDIR /workspace/MAAC

ENV PYTHONPATH=/workspace/MAAC:/workspace/multiagent-particle-envs
ENV MPLBACKEND=Agg
ENV SUPPRESS_MA_PROMPT=1
