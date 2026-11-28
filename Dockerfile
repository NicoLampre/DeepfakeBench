# Copyright@SCLBD
# This Dockerfile aims to build the base image for Deepfakbench.
FROM pytorch/pytorch:1.12.0-cuda11.3-cudnn8-devel

LABEL maintainer="Deepfake"

# Install dependencies outside of the base image
RUN DEBIAN_FRONTEND=noninteractive apt update && \
    apt install -y --no-install-recommends git automake \
    pkg-config \
    build-essential \
    ca-certificates \
    libfreetype6-dev \
    libtool \
    pkg-config \
    python-dev \
    python-distutils-extra \
    python3.7-dev \
    python3-pip \
    cmake \
    libgl1 \
    libglib2.0-0 \
    && \
    rm -rf /var/lib/apt/lists/* \
    && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3.7 0 \
    && \
    python3.7 -m pip install pip --upgrade 

WORKDIR /

# Install Python dependencies
RUN pip install --no-cache-dir certifi setuptools==59.5.0 && \
    pip install --no-cache-dir \
    dlib==19.24.0 \
    imageio==2.9.0 \
    imageio-ffmpeg \
    imgaug==0.4.0 \
    scipy==1.7.3 \
    seaborn==0.11.2 \
    pyyaml==6.0 \
    imutils==0.5.4 \
    opencv-python==4.6.0.66 \
    scikit-image==0.19.2 \
    scikit-learn==1.0.2 \
    efficientnet-pytorch==0.7.1 \
    timm==0.6.12 \
    segmentation-models-pytorch==0.3.2 \
    torchtoolbox==0.1.8.2 \
    tensorboard==2.10.1 \
    loralib \
    einops \
    transformers==4.21.3 \
    tokenizers==0.12.1 \
    filterpy \
    simplejson \
    kornia==0.6.12 \
    albumentations==1.3.1 \
    lmdb==1.4.1 \
    fvcore \
    iopath \
    pandas==1.3.5 \
    gradcam \
    git+https://github.com/openai/CLIP.git

ENV MODEL_NAME=deepfakebench

# Expose port
EXPOSE 6000
