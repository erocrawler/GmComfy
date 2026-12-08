# Build argument for base image selection
ARG BASE_IMAGE=nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04

# Stage 1: Base image with common dependencies
FROM ${BASE_IMAGE} AS base

# cache busting to force runpod retrys
ARG CACHE_BUST=20261208
RUN echo "Resetting cache: $CACHE_BUST"

# Build arguments for this stage with sensible defaults for standalone builds
ARG COMFYUI_VERSION=latest
ARG PYTORCH_CUDA_INDEX_URL=https://download.pytorch.org/whl/cu130

# Prevents prompts from packages asking for user input during installation
ENV DEBIAN_FRONTEND=noninteractive
# Prefer binary wheels over source distributions for faster pip installations
ENV PIP_PREFER_BINARY=1
# Ensures output from python is printed immediately to the terminal without buffering
ENV PYTHONUNBUFFERED=1
# Speed up some cmake builds
ENV CMAKE_BUILD_PARALLEL_LEVEL=8
ARG USE_FLASH_ATTN=true

# Install Python, git and other necessary tools
RUN apt-get update && apt-get install -y \
    python3.12 \
    python3.12-venv \
    git \
    wget \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    build-essential \
    python3-dev \
    && ln -sf /usr/bin/python3.12 /usr/bin/python \
    && ln -sf /usr/bin/pip3 /usr/bin/pip

# Clean up to reduce image size
RUN apt-get autoremove -y && apt-get clean -y && rm -rf /var/lib/apt/lists/*

# Install uv (latest) using official installer and create isolated venv
RUN wget -qO- https://astral.sh/uv/install.sh | sh \
    && ln -s /root/.local/bin/uv /usr/local/bin/uv \
    && ln -s /root/.local/bin/uvx /usr/local/bin/uvx \
    && uv venv /opt/venv

# Use the virtual environment for all subsequent commands
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# Install PyTorch 2.9.1
RUN uv pip install \
    "torch==2.9.1" \
    "torchaudio==2.9.1" \
    "torchvision==0.24.1" \
    --index-url ${PYTORCH_CUDA_INDEX_URL} \
    --only-binary=:all: \
    --upgrade \
    --break-system-packages

# Install comfy-cli + dependencies needed by it to install ComfyUI
# Also install Python runtime dependencies for the handler
RUN uv pip install \
    comfy-cli pip setuptools wheel packaging ninja \
    "runpod==1.7.13" requests websocket-client boto3 \
    "pycares==4.11.0" \
    --break-system-packages
    
# 2. Install the Flash Attention Wheel
RUN uv pip install --only-binary=:all: https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

# Install ComfyUI
RUN /usr/bin/yes | comfy --workspace /comfyui install --version "${COMFYUI_VERSION}" --nvidia

# Install Python dependencies declared by the installed ComfyUI workspace
RUN uv pip install -r /comfyui/requirements.txt --break-system-packages

# Make the ComfyUI workspace venv resolve to the shared image venv
RUN rm -rf /comfyui/.venv && ln -s /opt/venv /comfyui/.venv

# Change working directory to ComfyUI
WORKDIR /comfyui

# Support for the network volume
ADD src/extra_model_paths.yaml ./

# Go back to the root
WORKDIR /

# Add application code and scripts
ADD src/start.sh handler.py test_input.json ./
RUN chmod +x /start.sh

# Add script to install custom nodes
COPY scripts/comfy-node-install.sh /usr/local/bin/comfy-node-install
RUN chmod +x /usr/local/bin/comfy-node-install

# Prevent pip from asking for confirmation during uninstall steps in custom nodes
ENV PIP_NO_INPUT=1

# Install custom nodes and pre-cache models
RUN comfy-node-install comfyui-kjnodes comfyui-videohelpersuite ComfyUI-WanMoeKSampler comfyui_layerstyle ComfyUI-Crystools ComfyUI-GGUF ComfyUI-WanVideoWrapper comfyui-multigpu comfyui-longlook seedvr2_videoupscaler

# Install ComfyUI-PromptRelay custom node
WORKDIR /comfyui/custom_nodes
RUN git clone https://github.com/kijai/ComfyUI-PromptRelay.git && \
    cd ComfyUI-PromptRelay && \
    uv pip install -r requirements.txt --break-system-packages

# Install ComfyUI-CodecOPSD custom node (comfyui/ subfolder of Kiteretsu77/CodecOPSD;
# do NOT pip-install the root repo because it pins its own PyTorch).
ARG CODECOPSD_REF=bae7954c77f23c68a7d07f569b9525136d8341bb
RUN git clone --depth 1 https://github.com/Kiteretsu77/CodecOPSD.git /tmp/CodecOPSD && \
    git -C /tmp/CodecOPSD fetch --depth 1 origin "${CODECOPSD_REF}" && \
    git -C /tmp/CodecOPSD checkout -f FETCH_HEAD && \
    cp -r /tmp/CodecOPSD/comfyui /comfyui/custom_nodes/ComfyUI-CodecOPSD && \
    rm -rf /tmp/CodecOPSD && \
    uv pip install -r /comfyui/custom_nodes/ComfyUI-CodecOPSD/requirements.txt --break-system-packages

# H3 latent upscaler (LBH-123-AI/Minimax_h3_latent_Upscaler, conv_v1 fp16, 690,592,672 B) for the 768p
# two-stage mode. The workflows reference it as ..._3d_fp16_V2.safetensors (same bytes as the L40S copy);
# sha256 is verified. extra_model_paths.yaml also lists latent_upscale_models on the network volume.
RUN mkdir -p /comfyui/models/latent_upscale_models && \
    wget -q -O /comfyui/models/latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16_V2.safetensors \
      "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors" && \
    echo "043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2  /comfyui/models/latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16_V2.safetensors" | sha256sum -c -

# Copy helper script to switch Manager network mode at container start
COPY scripts/comfy-manager-set-mode.sh /usr/local/bin/comfy-manager-set-mode
RUN chmod +x /usr/local/bin/comfy-manager-set-mode

# Set the default command to run when starting the container
CMD ["/start.sh"]

# Stage 2: Final image with pre-cached models and nodes
FROM base AS final

ARG HUGGINGFACE_ACCESS_TOKEN
# Set default model type if none is provided
ARG MODEL_TYPE=flux1-dev-fp8

# Change working directory to ComfyUI
WORKDIR /comfyui

# Create necessary directories upfront
RUN mkdir -p models/checkpoints models/vae models/vae_approx models/unet models/clip

# Return to root
WORKDIR /
