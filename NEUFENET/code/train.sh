#!/bin/bash
#
# Train NEUFENET with GPU support via Docker
#

DOCKER_IMAGE="nvcr.io/nvidia/pytorch:24.11-py3"
WORKSPACE="/home/tahmid/Development/FEMNET/NEUFENET/code"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_${TIMESTAMP}.log"

echo "========================================"
echo "Training NEUFENET (Corrected U-Net)"
echo "Using NVIDIA PyTorch Container with GPU"
echo "========================================"
echo ""
echo "Timestamp: $TIMESTAMP"
echo "Log file: $LOG_FILE"
echo ""

docker run --rm --gpus all --ipc=host \
  -v $WORKSPACE:/workspace -w /workspace \
  $DOCKER_IMAGE \
  python neufenet_1d.py 2>&1 | tee "$LOG_FILE"

echo ""
echo "========================================"
echo "Training complete!"
echo "========================================"
echo "Results saved to: training_history.png"
echo "Log saved to: $LOG_FILE"
