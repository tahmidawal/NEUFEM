#!/bin/bash
#
# NEUFENET Full Convergence Testing Suite
# Tests against paper's claimed accuracies
# Paper claims: O(h²) L² convergence, O(h) H¹ convergence
#
# Note: Run with 'newgrp docker' first if you get GPU detection errors
#

DOCKER_IMAGE="nvcr.io/nvidia/pytorch:24.11-py3"
WORKSPACE="/home/tahmid/Development/FEMNET/NEUFENET/code"
RESULTS_DIR="$WORKSPACE/convergence_results"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

mkdir -p "$RESULTS_DIR"

echo "========================================"
echo "NEUFENET FULL CONVERGENCE TEST SUITE"
echo "========================================"
echo "Testing paper claims:"
echo "  - L² error convergence: O(h²)"
echo "  - H¹ error convergence: O(h)"
echo "  - Error bounds match classical FEM"
echo ""
echo "Results saved to: $RESULTS_DIR"
echo "========================================"
echo ""

# Main convergence test
echo "Running full convergence analysis..."
echo "This tests multiple mesh resolutions: 64, 128, 256"
echo ""

docker run --rm --gpus all --ipc=host \
  -v "$WORKSPACE":/workspace -w /workspace \
  $DOCKER_IMAGE \
  python3 << 'CONVERGENCE_EOF'

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterSciNotation
import sys
import json
sys.path.insert(0, '/workspace')

from neufenet_1d import (
    FEM1D, PoissonDataset, NEUFENET1D, NEUFENETLoss, NEUFENETTrainer
)
from torch.utils.data import DataLoader

print("="*70)
print("FULL CONVERGENCE TEST")
print("="*70)
print()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}\n")

# ========================================================================
# PHASE 1: Train models at different resolutions
# ========================================================================
print("PHASE 1: Training Models at Different Resolutions")
print("-"*70)

resolutions = [64, 128, 256]
trained_models = {}
training_histories = {}

for resolution in resolutions:
    print(f"\n[Resolution {resolution}]")
    print(f"Mesh size: h = 1/{resolution}")
    print(f"Nodes: {resolution + 1}")
    print()

    # Generate training data
    train_dataset = PoissonDataset(
        n_elements=resolution,
        k_range=(1, 10),
        n_samples=None  # All combinations: 10×10 = 100
    )
    val_dataset = PoissonDataset(
        n_elements=resolution,
        k_range=(1, 10),
        n_samples=20  # Random subset
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # Create and train model with corrected U-Net architecture
    model = NEUFENET1D(
        n_nodes=resolution + 1,
        base_channels=32,
        depth=3  # U-Net depth
    )

    loss_fn = NEUFENETLoss(
        n_elements=resolution,
        use_supervised=True  # Enable relative L2 monitoring
    )

    trainer = NEUFENETTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        lr=1e-3,
        device=device
    )

    # Train for fixed epochs
    trainer.train(n_epochs=50, print_every=10)

    # Store results
    trained_models[resolution] = model
    training_histories[resolution] = trainer.history

    print(f"\n✅ Model trained for resolution {resolution}")

print()

# ========================================================================
# PHASE 2: Convergence testing on a single parametric problem
# ========================================================================
print("\n" + "="*70)
print("PHASE 2: Convergence Testing")
print("="*70)
print()
print("Testing convergence for parametric problem: k1=5, k2=15")
print("(This problem is not in training data)")
print()

k_test = (5, 15)
convergence_results = {
    'resolutions': resolutions,
    'l2_errors': [],
    'h1_errors': [],
    'solutions': [],
    'true_solutions': [],
    'x_grids': []
}

with torch.no_grad():
    for resolution in resolutions:
        print(f"\n[Testing at resolution {resolution}]")

        model = trained_models[resolution].to(device)
        model.eval()

        # Generate test data at this resolution
        test_dataset = PoissonDataset(
            n_elements=resolution,
            k_range=k_test,
            n_samples=1
        )

        f = torch.FloatTensor(test_dataset.f_data).unsqueeze(1).to(device)
        u_true = test_dataset.u_data[0]
        x = test_dataset.x

        # Predict
        u_pred = model(f)
        u_pred_np = u_pred.cpu().numpy()[0, 0]

        # Compute L² error
        l2_error = np.sqrt(np.mean((u_pred_np - u_true)**2))

        # Compute H¹ error
        h = 1.0 / resolution
        du_pred = np.diff(u_pred_np) / h
        du_true = np.diff(u_true) / h
        h1_error = np.sqrt(
            np.mean((u_pred_np - u_true)**2) +
            np.mean((du_pred - du_true)**2)
        )

        convergence_results['l2_errors'].append(l2_error)
        convergence_results['h1_errors'].append(h1_error)
        convergence_results['solutions'].append(u_pred_np)
        convergence_results['true_solutions'].append(u_true)
        convergence_results['x_grids'].append(x)

        print(f"  L² error: {l2_error:.6e}")
        print(f"  H¹ error: {h1_error:.6e}")

print()

# ========================================================================
# PHASE 3: Analyze convergence rates
# ========================================================================
print("="*70)
print("PHASE 3: Convergence Rate Analysis")
print("="*70)
print()

h_values = np.array([1.0/res for res in resolutions])
l2_errors = np.array(convergence_results['l2_errors'])
h1_errors = np.array(convergence_results['h1_errors'])

# Compute convergence rates (log-log slope)
# slope = log(error2/error1) / log(h2/h1)
l2_slopes = []
h1_slopes = []

for i in range(len(resolutions)-1):
    l2_slope = np.log(l2_errors[i] / l2_errors[i+1]) / np.log(h_values[i] / h_values[i+1])
    h1_slope = np.log(h1_errors[i] / h1_errors[i+1]) / np.log(h_values[i] / h_values[i+1])

    l2_slopes.append(l2_slope)
    h1_slopes.append(h1_slope)

    print(f"Resolution {resolutions[i]} → {resolutions[i+1]}:")
    print(f"  L² convergence rate: {l2_slope:.3f} (theory: 2.0)")
    print(f"  H¹ convergence rate: {h1_slope:.3f} (theory: 1.0)")
    print()

avg_l2_slope = np.mean(l2_slopes)
avg_h1_slope = np.mean(h1_slopes)

print(f"Average L² convergence rate: {avg_l2_slope:.3f} (target: 2.0)")
print(f"Average H¹ convergence rate: {avg_h1_slope:.3f} (target: 1.0)")
print()

# Check if convergence rates match theory
l2_matches = abs(avg_l2_slope - 2.0) < 0.5  # Within 0.5 of theory
h1_matches = abs(avg_h1_slope - 1.0) < 0.5

print("Convergence Assessment:")
if l2_matches:
    print(f"  ✅ L² convergence: MATCHES THEORY (slope ≈ 2)")
else:
    print(f"  ⚠️ L² convergence: DOES NOT MATCH (slope ≈ {avg_l2_slope:.2f})")

if h1_matches:
    print(f"  ✅ H¹ convergence: MATCHES THEORY (slope ≈ 1)")
else:
    print(f"  ⚠️ H¹ convergence: DOES NOT MATCH (slope ≈ {avg_h1_slope:.2f})")

print()

# ========================================================================
# PHASE 4: Visualization and reporting
# ========================================================================
print("="*70)
print("PHASE 4: Generating Plots and Reports")
print("="*70)
print()

# Plot 1: Solutions at different resolutions
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Solutions
for i, res in enumerate(resolutions):
    x = convergence_results['x_grids'][i]
    u_pred = convergence_results['solutions'][i]
    u_true = convergence_results['true_solutions'][i]

    if i == 0:
        axes[0].plot(x, u_true, 'k--', linewidth=2.5, label='FEM Ground Truth', zorder=10)

    axes[0].plot(x, u_pred, '-', linewidth=1.5, alpha=0.8, label=f'NEUFENET (N={res})')

axes[0].set_xlabel('x', fontsize=12)
axes[0].set_ylabel('u(x)', fontsize=12)
axes[0].set_title(f'Solutions at Different Resolutions (k1={k_test[0]}, k2={k_test[1]})', fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Right: Errors
for i, res in enumerate(resolutions):
    x = convergence_results['x_grids'][i]
    error = np.abs(convergence_results['solutions'][i] - convergence_results['true_solutions'][i])
    axes[1].plot(x, error, '-', linewidth=1.5, label=f'N={res} (L²={convergence_results["l2_errors"][i]:.2e})')

axes[1].set_xlabel('x', fontsize=12)
axes[1].set_ylabel('|u_pred - u_true|', fontsize=12)
axes[1].set_title('Pointwise Errors at Different Resolutions', fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/workspace/convergence_results/01_solutions_and_errors.png', dpi=150, bbox_inches='tight')
print("✅ Saved: 01_solutions_and_errors.png")

# Plot 2: Convergence rates (log-log)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# L² convergence
axes[0].loglog(h_values, l2_errors, 'o-', linewidth=2, markersize=8, label='NEUFENET L²')

# Reference lines
h_ref = h_values
ref_l2_slope2 = l2_errors[0] / (h_values[0]**2) * h_ref**2
ref_l2_slope1 = l2_errors[0] / h_values[0] * h_ref

axes[0].loglog(h_ref, ref_l2_slope2, '--', linewidth=1.5, alpha=0.6, label='O(h²) reference')
axes[0].loglog(h_ref, ref_l2_slope1, ':', linewidth=1.5, alpha=0.6, label='O(h) reference')

axes[0].set_xlabel('h (mesh size)', fontsize=12)
axes[0].set_ylabel('L² Error', fontsize=12)
axes[0].set_title(f'L² Error Convergence (slope ≈ {avg_l2_slope:.2f})', fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, which='both', alpha=0.3)

# H¹ convergence
axes[1].loglog(h_values, h1_errors, 's-', linewidth=2, markersize=8, label='NEUFENET H¹')

# Reference lines
ref_h1_slope1 = h1_errors[0] / h_values[0] * h_ref
ref_h1_slope2 = h1_errors[0] / (h_values[0]**2) * h_ref**2

axes[1].loglog(h_ref, ref_h1_slope1, '--', linewidth=1.5, alpha=0.6, label='O(h) reference')
axes[1].loglog(h_ref, ref_h1_slope2, ':', linewidth=1.5, alpha=0.6, label='O(h²) reference')

axes[1].set_xlabel('h (mesh size)', fontsize=12)
axes[1].set_ylabel('H¹ Error', fontsize=12)
axes[1].set_title(f'H¹ Error Convergence (slope ≈ {avg_h1_slope:.2f})', fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.savefig('/workspace/convergence_results/02_convergence_rates.png', dpi=150, bbox_inches='tight')
print("✅ Saved: 02_convergence_rates.png")

# Plot 3: Training histories
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

for i, res in enumerate(resolutions):
    hist = training_histories[res]

    axes[0].plot(hist['train_loss'], label=f'Train (N={res})', linewidth=1.5)
    if 'train_relative_l2' in hist and len(hist['train_relative_l2']) > 0:
        axes[1].plot(hist['train_relative_l2'], label=f'Rel-L2 (N={res})', linewidth=1.5)
    axes[2].plot(hist['train_energy_loss'], label=f'Energy (N={res})', linewidth=1.5)

axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Total Loss (Energy)', fontsize=12)
axes[0].set_title('Total Training Loss (Data-Free)', fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)
axes[0].set_yscale('log')

axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Relative L2 Error', fontsize=12)
axes[1].set_title('Relative L2 Error (Monitoring)', fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)
axes[1].set_yscale('log')

axes[2].set_xlabel('Epoch', fontsize=12)
axes[2].set_ylabel('Energy Loss', fontsize=12)
axes[2].set_title('Energy Loss Component', fontsize=12)
axes[2].legend(fontsize=10)
axes[2].grid(True, alpha=0.3)
axes[2].set_yscale('log')

plt.tight_layout()
plt.savefig('/workspace/convergence_results/03_training_history.png', dpi=150, bbox_inches='tight')
print("✅ Saved: 03_training_history.png")

# ========================================================================
# PHASE 5: Save detailed results
# ========================================================================
print()
print("="*70)
print("PHASE 5: Detailed Results Report")
print("="*70)
print()

results_dict = {
    'test_case': f'k1={k_test[0]}, k2={k_test[1]}',
    'resolutions': resolutions,
    'h_values': h_values.tolist(),
    'l2_errors': l2_errors.tolist(),
    'h1_errors': h1_errors.tolist(),
    'l2_convergence_rate': float(avg_l2_slope),
    'h1_convergence_rate': float(avg_h1_slope),
    'l2_theory_rate': 2.0,
    'h1_theory_rate': 1.0,
}

# Save JSON
with open('/workspace/convergence_results/convergence_results.json', 'w') as f:
    json.dump(results_dict, f, indent=2)
print("✅ Saved: convergence_results.json")

# Save detailed text report
with open('/workspace/convergence_results/convergence_report.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("NEUFENET CONVERGENCE TEST RESULTS\n")
    f.write("="*70 + "\n\n")

    f.write("TEST CASE: Parametric Poisson Problem\n")
    f.write(f"  k1 = {k_test[0]}\n")
    f.write(f"  k2 = {k_test[1]}\n")
    f.write(f"  Problem: -u'' = sin(2π{k_test[0]}x) + sin(2π{k_test[1]}x)\n\n")

    f.write("CONVERGENCE RESULTS:\n")
    f.write("-"*70 + "\n")
    f.write(f"{'Resolution':<15} {'h':<15} {'L² Error':<15} {'H¹ Error':<15}\n")
    f.write("-"*70 + "\n")

    for i, res in enumerate(resolutions):
        f.write(f"{res:<15} {h_values[i]:<15.6f} {l2_errors[i]:<15.6e} {h1_errors[i]:<15.6e}\n")

    f.write("\n" + "="*70 + "\n")
    f.write("CONVERGENCE RATES (from log-log regression):\n")
    f.write("="*70 + "\n")
    f.write(f"Average L² rate: {avg_l2_slope:.4f} (theory: 2.0)\n")
    f.write(f"Average H¹ rate: {avg_h1_slope:.4f} (theory: 1.0)\n\n")

    f.write("ASSESSMENT:\n")
    if l2_matches:
        f.write(f"✅ L² convergence MATCHES theory (within ±0.5 of slope 2)\n")
    else:
        f.write(f"⚠️ L² convergence does NOT match theory\n")

    if h1_matches:
        f.write(f"✅ H¹ convergence MATCHES theory (within ±0.5 of slope 1)\n")
    else:
        f.write(f"⚠️ H¹ convergence does NOT match theory\n")

print("✅ Saved: convergence_report.txt")

print("\n" + "="*70)
print("CONVERGENCE TEST COMPLETE")
print("="*70)
print(f"\nResults directory: /workspace/convergence_results/")
print("Files generated:")
print("  - 01_solutions_and_errors.png")
print("  - 02_convergence_rates.png")
print("  - 03_training_history.png")
print("  - convergence_results.json")
print("  - convergence_report.txt")

CONVERGENCE_EOF

if [ $? -ne 0 ]; then
    echo "❌ CONVERGENCE TEST FAILED"
    exit 1
fi

echo ""
echo "========================================"
echo "✅ FULL TEST SUITE COMPLETED"
echo "========================================"
echo ""
echo "Next steps:"
echo "  1. Check plots in: $RESULTS_DIR"
echo "  2. Review convergence_report.txt for detailed analysis"
echo "  3. Compare convergence rates with paper's claims"
echo ""
