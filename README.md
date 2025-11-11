# Neural FEM - Restructured Codebase

## Directory Structure

```
NEURAL-FEM/
├── data/               # Centralized data storage with train/val/test splits
│   └── *.npz          # Generated dataset files (includes split indices)
├── datasets/           # Data generation scripts
│   └── generate_fem_2d_dataset.py
├── model/              # Neural network model definitions
│   ├── two_matrix.py   # TwoMatrix model (baseline)
│   └── two_cube.py     # TwoCube model (rank-R bilinear sum)
├── fem/                # FEM implementations
│   ├── fem_2d.py       # Traditional 2D FEM solver
│   └── fem_2d_neural.py # Neural FEM solver and utilities
├── data_analysis/      # Data inspection and analysis
│   ├── inspect_dataset.py
│   ├── visualize_dataset.py
│   ├── plot_random_samples.py
│   ├── plot_predictions.py
│   └── test_neural_generalization.py
├── test_scripts/       # Model testing and evaluation scripts
│   └── test_two_cube_performance.py
├── train/              # Training scripts
│   └── train_fem_2d_dense.py
├── save/               # Saved model checkpoints (timestamped)
├── results/            # Test results and analysis (timestamped)
├── plots/              # All plots organized by category
│   ├── training/       # Training progress and comparison plots
│   ├── data_analysis/  # Dataset visualization plots
│   ├── model_evaluation/ # Model performance plots
│   └── generalization/ # Generalization test results
└── README.md
```

## Key Components

### Model Architectures

#### TwoMatrix (Baseline)
- Architecture: `Y = W1 @ X @ W2^T`
- Parameters: 2,883 (for 31×31 reshape)
- Relative RMSE: ~3.6% (rank=1 equivalent)

#### TwoCube (Rank-R Bilinear Sum)
- Architecture: `Y = sum_{r=1}^R coeff[r] * (W1[r] @ X @ W2[r]^T)`
- Parameters: `R*m*m + R*n*n + R + (m*n)`
  - R=2: 4,807 params → 3.58% RelRMSE
  - R=4: 8,653 params → 0.78% RelRMSE
  - R=16: 31,729 params → 0.036% RelRMSE
- Best model: R=16 achieves 0.19% ± 0.07% error vs traditional FEM on unseen test data

### Dataset with Train/Val/Test Splits
- **70/15/15 split** with fixed seeds for reproducibility
- Splits saved in `.npz` file (`train_indices`, `val_indices`, `test_indices`)
- Ensures truly unseen evaluation during testing
- Backward compatible with old 80/20 split datasets

### Data Flow
1. **data/**: Centralized storage with explicit train/val/test splits
2. **datasets/**: Scripts to generate training data with varying k parameters
3. **train/**: Train TwoMatrix or TwoCube models on F_interior → alpha_interior mapping
4. **save/**: Store trained model checkpoints with model_type and rank metadata
5. **fem/**: Auto-detect model type and rank from checkpoint for neural FEM solving
6. **test_scripts/**: Run comprehensive tests on unseen data with timestamped results
7. **results/**: Organized test results with timestamps, error distributions, and summaries
8. **data_analysis/**: Evaluate performance and generalization
9. **plots/**: Organized visualization outputs

### Usage

#### Generate Dataset with Train/Val/Test Splits
```bash
cd /home/tahmid/Development/NEURAL-FEM
source ~/venv/bin/activate
python datasets/generate_fem_2d_dataset.py
```

#### Training TwoMatrix (Baseline)
```bash
python train/train_fem_2d_dense.py --model two_matrix --device cuda
```

#### Training TwoCube (Recommended)
```bash
# Rank 2
python train/train_fem_2d_dense.py --model two_cube --rank 2 --device cuda

# Rank 4 (good balance)
python train/train_fem_2d_dense.py --model two_cube --rank 4 --device cuda

# Rank 16 (best performance)
python train/train_fem_2d_dense.py --model two_cube --rank 16 --epochs 1000 --device cuda
```

#### Neural FEM Solving (Auto-detects model type and rank)
```bash
python fem/fem_2d_neural.py
```

#### Test on Unseen Data (Recommended)
```bash
# Quick test (10 random samples)
python test_scripts/test_two_cube_performance.py

# Test with more samples
python test_scripts/test_two_cube_performance.py --n-samples 30

# Test with plots saved to results/
python test_scripts/test_two_cube_performance.py --n-samples 20 --save-plots

# Full test set evaluation (150 samples, takes a few minutes)
python test_scripts/test_two_cube_performance.py --full-test
```

Results are saved in timestamped directories:
- `results/two_cube_test_YYYYMMDD_HHMMSS/` for random sample tests
- `results/two_cube_full_test_YYYYMMDD_HHMMSS/` for full test set

Each results directory contains:
- `test_results.npz` or `full_test_results.npz` - Raw error data and k parameters
- `summary.txt` - Human-readable performance summary
- `error_distribution.png` - Error histogram and by-sample plot (if --save-plots)
- `comparison_sample_XXX.png` - Detailed comparison plots for each test sample showing:
  - True analytical solution
  - Traditional FEM solution
  - Neural network solution
  - Error maps (Neural vs FEM, FEM vs Analytical, Neural vs Analytical)

#### Dataset Inspection
```bash
python data_analysis/inspect_dataset.py
python data_analysis/visualize_dataset.py
```

## Performance

### TwoCube Model (Rank=16)
- **Training Data Error**: 0.036% RelRMSE
- **Unseen Test Data Error**: 0.19% ± 0.07% vs traditional FEM
- **Speed**: ~0.05 ms/inference (~200k samples/sec)
- **Model Size**: 31,729 parameters
- **Generalization**: Excellent on held-out test split

### Model Comparison
| Model      | Rank | Params | Val RelRMSE | Test vs FEM RelRMSE |
|------------|------|--------|-------------|---------------------|
| two_matrix | 1    | 2,883  | ~3.6%       | ~3.6%               |
| two_cube   | 2    | 4,807  | 3.58%       | ~0.3%               |
| two_cube   | 4    | 8,653  | 0.78%       | ~0.2%               |
| two_cube   | 16   | 31,729 | 0.036%      | 0.19% ± 0.07%       |

## Organization Benefits

1. **Clear Separation**: Each component has dedicated directory
2. **Timestamped Results**: Models and results organized by time
3. **Explicit Splits**: Train/val/test splits saved for reproducibility
4. **Auto-detection**: fem_2d_neural.py auto-detects model type and rank from checkpoint
5. **Modular Design**: Easy to extend and maintain
6. **Reproducible**: Fixed seeds and explicit data splits
