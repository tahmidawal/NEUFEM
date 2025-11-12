#!/bin/bash
#
# Start full NEUFENET training with monitoring
#

set -e

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_${TIMESTAMP}.log"

echo "========================================"
echo "Starting NEUFENET Full Training"
echo "========================================"
echo "Timestamp: $TIMESTAMP"
echo "Log file: $LOG_FILE"
echo ""
echo "This will:"
echo "  - Train models at resolutions: 64, 128, 256"
echo "  - Run 50 epochs per resolution"
echo "  - Test convergence rates"
echo "  - Generate plots and reports"
echo ""
echo "Estimated time: 30-60 minutes"
echo "========================================"
echo ""

# Run with output to both terminal and log file
./run_full_convergence.sh 2>&1 | tee "$LOG_FILE"

echo ""
echo "========================================"
echo "Training Complete!"
echo "========================================"
echo "Log saved to: $LOG_FILE"
echo "Results in: convergence_results/"
echo ""
