#!/bin/bash
#
# Wrapper script to run NEUFENET tests with proper GPU access
# This handles the newgrp docker requirement automatically
#

set -e

echo "========================================"
echo "NEUFENET Test Runner with GPU Support"
echo "========================================"
echo ""

# Check if user is in docker group
if ! groups | grep -q docker; then
    echo "⚠️  Warning: You are not in the 'docker' group"
    echo "   Run: sudo usermod -aG docker $USER"
    echo "   Then logout and login again"
    echo ""
fi

# Check if Docker is running
if ! docker ps > /dev/null 2>&1; then
    echo "❌ Error: Docker is not running or you don't have permission"
    echo ""
    echo "Solutions:"
    echo "  1. Start Docker: sudo systemctl start docker"
    echo "  2. Add yourself to docker group: sudo usermod -aG docker $USER"
    echo "  3. Run in a new shell: newgrp docker"
    echo ""
    exit 1
fi

# Check for NVIDIA GPU
if ! command -v nvidia-smi &> /dev/null; then
    echo "⚠️  Warning: nvidia-smi not found. GPU may not be available."
    echo ""
fi

# Check for nvidia-docker runtime
if ! docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi &> /dev/null; then
    echo "⚠️  Warning: NVIDIA Docker runtime may not be properly configured"
    echo "   Tests will run on CPU instead"
    echo ""
fi

echo "Select test to run:"
echo "  1) Quick convergence tests (5 tests, ~5 minutes)"
echo "  2) Full convergence suite (multiple resolutions, ~30 minutes)"
echo "  3) Architecture test only (quick validation)"
echo ""
read -p "Enter choice [1-3]: " choice

case $choice in
    1)
        echo ""
        echo "Running quick convergence tests..."
        echo ""
        exec ./run_convergence_tests.sh
        ;;
    2)
        echo ""
        echo "Running full convergence suite..."
        echo "This will train models at resolutions: 64, 128, 256"
        echo ""
        read -p "Continue? [y/N]: " confirm
        if [[ $confirm == [yY] ]]; then
            exec ./run_full_convergence.sh
        else
            echo "Cancelled."
            exit 0
        fi
        ;;
    3)
        echo ""
        echo "Running architecture test..."
        echo ""
        docker run --rm --gpus all --ipc=host \
            -v "$(pwd)":/workspace -w /workspace \
            nvcr.io/nvidia/pytorch:24.11-py3 \
            python3 test_architecture.py
        ;;
    *)
        echo "Invalid choice"
        exit 1
        ;;
esac
