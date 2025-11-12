# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Quick Start Commands

### Dataset Generation
```bash
python datasets/generate_fem_2d_dataset.py
# Creates train/val/test splits: 70%/15%/15%
# Outputs: data/fem_2d_dataset_{n_samples}samples_{timestamp}.npz + metadata.json
```

### Model Training
```bash
# TwoCube rank-16 (recommended, best performance)
python train/train_fem_2d_dense.py --model two_cube --rank 16 --epochs 1000 --device cuda

# TwoCube rank-4 (good balance of performance/parameters)
python train/train_fem_2d_dense.py --model two_cube --rank 4 --device cuda

# TwoMatrix baseline
python train/train_fem_2d_dense.py --model two_matrix --device cuda
# Outputs: save/dense_spmv_results_{timestamp}/ with checkpoint, state.csv, config.json
```

### Model Testing
```bash
# Quick test on 10 random unseen samples
python test_scripts/test_two_cube_performance.py

# Test with plots (saves to results/)
python test_scripts/test_two_cube_performance.py --n-samples 20 --save-plots

# Full test set evaluation (150 samples)
python test_scripts/test_two_cube_performance.py --full-test
```

### Data Analysis
```bash
python data_analysis/inspect_dataset.py      # Dataset statistics
python data_analysis/visualize_dataset.py    # Sample visualization
python data_analysis/test_neural_generalization.py  # Generalization analysis
```

## Architecture Overview

### High-Level Structure
```
datasets/              - Data generation pipeline
├─ generate_fem_2d_dataset.py    # Generates training data with explicit train/val/test splits

fem/                   - FEM implementations
├─ fem_2d.py          # Traditional 2D FEM solver (Poisson equation)
└─ fem_2d_neural.py   # Neural FEM solver + auto-model detection

model/                 - Neural network architectures
├─ two_matrix.py      # Baseline: Y = W1 @ X @ W2^T
├─ two_cube.py        # Rank-R bilinear sum (main model)
└─ unet_fem.py        # UNet alternative architecture

train/                 - Training scripts
└─ train_fem_2d_dense.py      # Main training with checkpointing & early stopping

test_scripts/          - Model evaluation
└─ test_two_cube_performance.py # Comprehensive testing on unseen data

data_analysis/         - Analysis and visualization
├─ inspect_dataset.py
├─ visualize_dataset.py
├─ plot_random_samples.py
├─ plot_predictions.py
└─ test_neural_generalization.py

save/                  - Trained model checkpoints (timestamped)
results/               - Test results and metrics (timestamped)
plots/                 - All visualization outputs
data/                  - Dataset storage (.npz files with split indices)
```

## Core System Design

### Problem Formulation
- **PDE**: 2D Poisson equation with parametric coefficients: `-∇²u = f` on [0,1]×[0,1]
- **Mesh**: Fixed 32×32 structured triangular mesh = 961 interior DOFs
- **Parameters**: k1, k2, k3, k4 ∈ [1, 15] vary the boundary conditions
- **Learning Task**: F_interior → α_interior (FEM coefficient prediction)

### Data Pipeline
```
Raw parameters (k1, k2, k3, k4)
    ↓
Assemble load vector F_interior via FEM
    ↓
Solve K @ α_interior = F_interior using sparse solver
    ↓
Create 70/15/15 train/val/test splits (fixed seed=42)
    ↓
Save: F_interior, α_interior, k_params, split_indices in .npz file
    ↓
Normalize to [-1, 1] range during training
```

### Model Architecture (TwoCube - Main)
```
Y = Σ(r=1 to R) coeff[r] * (W1[r] @ X @ W2[r]^T)

Where:
- X = 31×31 reshaped F_interior (interior DOFs)
- Y = 31×31 reshaped α_interior prediction
- Parameters: R*m² + R*n² + R + mn
  - R=2: 4,807 params → 3.58% RelRMSE
  - R=4: 8,653 params → 0.78% RelRMSE
  - R=16: 31,729 params → 0.036% RelRMSE (best)
```

### Training Pipeline
```
Load dataset → Normalize to [-1, 1]
    ↓
For each epoch:
  ├─ Train on mini-batches (shuffle training set)
  ├─ Validate on held-out validation set
  └─ Save best checkpoint (lowest val loss)
    ↓
Apply early stopping if no improvement
    ↓
Checkpoint includes: model_state_dict, model_type, rank, normalization_params
```

### Inference & Model Detection
```
Load checkpoint from save/ directory
    ↓
Auto-detect: model_type ("two_matrix" or "two_cube") + rank
    ↓
Instantiate correct model with metadata
    ↓
For inference:
  ├─ Assemble F_interior from k parameters
  ├─ Normalize using cached normalization statistics
  ├─ Predict α_interior_normalized
  ├─ Denormalize to get α_interior
  └─ Return full solution (interior + boundary zeros)
```

## Key Implementation Details

### Dataset Structure (in .npz files)
- **F_interior**: (n_samples, 961) - load vectors
- **alpha_interior**: (n_samples, 961) - FEM coefficients (training targets)
- **k_params**: (n_samples, 4) - parameter values
- **train_indices**: indices for 70% training set
- **val_indices**: indices for 15% validation set
- **test_indices**: indices for 15% unseen test set
- **x_mesh, y_mesh**: mesh coordinates for visualization
- **normalization_params**: min/max for denormalization

### Normalization
- Training: Normalize F_interior and α_interior to [-1, 1] using min-max
- Stored in checkpoint metadata for inference-time denormalization
- Essential for stable neural network training

### Error Metrics
```
Relative RMSE = ||prediction - target|| / ||target||
Computed against:
  1. Traditional FEM solution (training target)
  2. Analytical solution (true ground truth)
  3. Per-sample and aggregated statistics
```

### Checkpoint Format
Each model checkpoint contains:
- `model_state_dict`: Neural network weights
- `model_type`: "two_matrix" or "two_cube"
- `rank`: R parameter (only for two_cube)
- `norm_f_min, norm_f_max`: Normalization bounds for F
- `norm_alpha_min, norm_alpha_max`: Normalization bounds for α
- `epoch`, `train_loss`, `val_loss`: Training metadata

## Model Comparison

| Model | Rank | Parameters | Val RelRMSE | Test vs FEM |
|-------|------|-----------|-------------|------------|
| TwoMatrix | 1 | 2,883 | ~3.6% | ~3.6% |
| TwoCube | 2 | 4,807 | 3.58% | ~0.3% |
| TwoCube | 4 | 8,653 | 0.78% | ~0.2% |
| TwoCube | 16 | 31,729 | 0.036% | 0.19% ± 0.07% |

**Best Model**: TwoCube rank-16 achieves 0.19% error vs traditional FEM on unseen test data with inference speed of ~200k samples/sec.

## Important Files to Know

### Core FEM Implementation
- `fem/fem_2d.py:solve_2d_poisson()` - Solves K @ α = F using sparse linear solver
- `fem/fem_2d.py:assemble_stiffness_matrix()` - Builds FEM stiffness matrix (mesh-independent)
- `fem/fem_2d.py:analytical_solution()` - Computes exact solution for validation

### Neural Model Loading
- `fem/fem_2d_neural.py:load_trained_neural_network()` - Auto-detects model type/rank from checkpoint
- Uses `sorted(glob.glob(...))[-1]` to find latest checkpoint in save/

### Dataset Generation
- `datasets/generate_fem_2d_dataset.py` - Only entry point for new dataset creation
- Fixed seed=42 ensures reproducible 70/15/15 splits
- Always appends splits to .npz file for backward compatibility

### Training Entry Point
- `train/train_fem_2d_dense.py` - Only training script
- Saves checkpoints with full metadata including normalization parameters
- Results directory: `save/dense_spmv_results_{timestamp}/`

## Experimental Tracking

### Results Organization
```
save/dense_spmv_results_{timestamp}/
├─ {model}_{rank}_best.pth      # Best checkpoint (lowest val loss)
├─ {model}_{rank}_state.csv     # Training history (epoch, losses)
└─ {model}_{rank}_config.json   # Hyperparameters used

results/two_cube_test_{timestamp}/
├─ test_results.npz              # Raw error data
├─ summary.txt                   # Human-readable performance summary
├─ error_distribution.png        # Error histograms and by-sample plots
└─ comparison_sample_*.png       # Detailed visualizations per sample
```

### Model Selection
Always use the **latest checkpoint** (auto-detected by timestamp) in `save/` directory unless you specifically need to compare against an older model.

## Design Philosophy

1. **Modular Separation**: Each component (data, model, training, testing) in dedicated directory
2. **Reproducibility**: Fixed seeds, explicit train/val/test splits, timestamped artifacts
3. **Auto-detection**: Models carry metadata for plug-and-play inference (no manual configuration needed)
4. **Mesh Efficiency**: Fixed mesh means stiffness matrix K is constant across all samples
5. **Theoretical Grounding**: Built on traditional FEM (unlike pointwise prediction methods)

## NEUFENET Reference

The `NEUFENET/` directory contains research on alternative FEM-based neural architectures using:
- **Loss Function**: Weighted Galerkin (energy functional, not residual-based)
- **Architecture**: U-Net with skip connections
- **Advantage**: Theoretical bounds on convergence (mesh convergence analysis)
- **Trade-off**: Mesh-based (memory intensive) vs field-based prediction (better PDE structure)

Current main implementation (TwoCube) is simpler data-driven approach; NEUFENET represents higher-theoretical-fidelity alternative.

## REPL/Interactive Development

When running interactive analysis:
```python
import numpy as np
from fem.fem_2d import solve_2d_poisson, analytical_solution
from fem.fem_2d_neural import load_trained_neural_network, solve_2d_poisson_neural
from datasets.generate_fem_2d_dataset import load_data

# Load dataset
data = load_data("data/fem_2d_dataset_1000samples_20251111_194604.npz")
F_interior, alpha_interior = data['F_interior'], data['alpha_interior']

# Load model (auto-detects type and rank)
model, device, norm_params = load_trained_neural_network()

# Make predictions
alpha_pred = model(torch.from_numpy(F_interior[:10])).detach().numpy()
```
