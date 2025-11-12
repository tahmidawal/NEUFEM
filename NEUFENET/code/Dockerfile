# Personal PyTorch environment for ASR-for-PDEs
# Based on NVIDIA PyTorch with CUDA support for ARM64

FROM nvcr.io/nvidia/pytorch:24.11-py3

# Set working directory
WORKDIR /workspace

# Install your specific packages
RUN pip install --no-cache-dir \
    tensorboardX
    # Add any other packages you need here, one per line
    # example-package \
    # another-package

# Optional: Set environment variables
ENV PYTHONUNBUFFERED=1

# The container will use whatever command you pass to docker run
