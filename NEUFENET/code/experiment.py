"""
Quick Experimentation Script for NEUFENET

This script allows you to quickly test different configurations without
running the full training pipeline. Useful for:
- Testing different resolutions
- Quick convergence checks
- Debugging
- Understanding individual components
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from neufenet_1d import (
    FEM1D, PoissonDataset, NEUFENET1D, NEUFENETLoss,
    NEUFENETTrainer, test_convergence, visualize_predictions
)
from torch.utils.data import DataLoader


def experiment_1_fem_basics():
    """
    Experiment 1: Understand FEM solver

    Learn:
    - How FEM discretizes the PDE
    - Effect of mesh resolution
    - Convergence of FEM solutions
    """
    print("\n" + "="*80)
    print("EXPERIMENT 1: FEM Basics")
    print("="*80)

    # Test problem: k1=3, k2=7
    k1, k2 = 3, 7

    # Test different resolutions
    resolutions = [16, 32, 64, 128, 256]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Solve at different resolutions
    solutions = []
    x_grids = []

    for n_elem in resolutions:
        fem = FEM1D(n_elem)
        x = fem.x
        f = np.sin(2*np.pi*k1*x) + np.sin(2*np.pi*k2*x)
        u = fem.solve(f)

        solutions.append(u)
        x_grids.append(x)

        # Plot solution
        axes[0].plot(x, u, label=f'N={n_elem}', alpha=0.7)

    axes[0].set_xlabel('x')
    axes[0].set_ylabel('u(x)')
    axes[0].set_title(f'FEM Solutions at Different Resolutions (k1={k1}, k2={k2})')
    axes[0].legend()
    axes[0].grid(True)

    # Compute convergence
    # Use finest solution as reference
    u_ref = solutions[-1]
    x_ref = x_grids[-1]

    errors = []
    for i in range(len(resolutions) - 1):
        u = solutions[i]
        # Interpolate to finest grid for comparison
        u_interp = np.interp(x_ref, x_grids[i], u)
        error = np.sqrt(np.mean((u_interp - u_ref)**2))
        errors.append(error)

    # Plot convergence
    h_values = [1.0/n for n in resolutions[:-1]]
    axes[1].loglog(h_values, errors, 'o-', label='L2 error')
    axes[1].loglog(h_values, [h**2 * errors[0] / h_values[0]**2 for h in h_values],
                   '--', label='O(h²) reference', alpha=0.5)
    axes[1].set_xlabel('h (element size)')
    axes[1].set_ylabel('L2 Error')
    axes[1].set_title('FEM Convergence')
    axes[1].legend()
    axes[1].grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/tahmid/Development/FEMNET/NEUFENET/code/exp1_fem_basics.png', dpi=150)
    print("Plot saved to exp1_fem_basics.png")

    # Print observations
    print("\nObservations:")
    print(f"- Solutions converge as mesh is refined")
    print(f"- Error decreases quadratically with h (O(h²) for linear elements)")
    print(f"- At N=256: error ≈ {errors[-1]:.2e} (relative to N=512)")


def experiment_2_dataset_exploration():
    """
    Experiment 2: Explore the dataset

    Learn:
    - Diversity of parametric solutions
    - Effect of k1, k2 on solution
    - Data distribution
    """
    print("\n" + "="*80)
    print("EXPERIMENT 2: Dataset Exploration")
    print("="*80)

    # Create dataset
    dataset = PoissonDataset(n_elements=128, k_range=(1, 10), n_samples=None)

    print(f"Dataset size: {len(dataset)} samples")
    print(f"k1 range: {dataset.k1_list.min()} to {dataset.k1_list.max()}")
    print(f"k2 range: {dataset.k2_list.min()} to {dataset.k2_list.max()}")

    # Visualize random samples
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    axes = axes.flatten()

    indices = np.random.choice(len(dataset), size=9, replace=False)

    for i, idx in enumerate(indices):
        f, u = dataset[idx]
        f = f.numpy()[0]
        u = u.numpy()[0]
        x = dataset.x

        k1 = dataset.k1_list[idx]
        k2 = dataset.k2_list[idx]

        ax = axes[i]
        ax.plot(x, f, 'b-', alpha=0.5, label='f(x)')
        ax.plot(x, u, 'r-', linewidth=2, label='u(x)')
        ax.set_title(f'k1={k1}, k2={k2}', fontsize=10)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend()

    plt.tight_layout()
    plt.savefig('/home/tahmid/Development/FEMNET/NEUFENET/code/exp2_dataset.png', dpi=150)
    print("Plot saved to exp2_dataset.png")

    # Statistics
    print("\nDataset statistics:")
    print(f"Source function f - mean: {dataset.f_data.mean():.3f}, std: {dataset.f_data.std():.3f}")
    print(f"Solution u - mean: {dataset.u_data.mean():.3f}, std: {dataset.u_data.std():.3f}")
    print(f"Max |u|: {np.abs(dataset.u_data).max():.3f}")


def experiment_3_architecture_test():
    """
    Experiment 3: Test network architecture

    Learn:
    - Forward pass behavior
    - Boundary condition enforcement
    - Parameter count for different configs
    """
    print("\n" + "="*80)
    print("EXPERIMENT 3: Architecture Testing")
    print("="*80)

    n_nodes = 129  # 128 elements

    # Test different architectures
    configs = [
        {'base_channels': 16, 'n_blocks': 2, 'name': 'Small'},
        {'base_channels': 32, 'n_blocks': 4, 'name': 'Medium'},
        {'base_channels': 64, 'n_blocks': 6, 'name': 'Large'},
    ]

    print("\nArchitecture comparison:")
    print("-" * 60)

    for config in configs:
        model = NEUFENET1D(n_nodes=n_nodes,
                          base_channels=config['base_channels'],
                          n_blocks=config['n_blocks'])

        n_params = sum(p.numel() for p in model.parameters())

        # Test forward pass
        dummy_input = torch.randn(1, 1, n_nodes)
        output = model(dummy_input)

        # Check BC enforcement
        bc_satisfied = (output[0, 0, 0].item() == 0.0 and
                       output[0, 0, -1].item() == 0.0)

        print(f"{config['name']:8s} | Params: {n_params:8,d} | "
              f"BC satisfied: {bc_satisfied}")

    print("-" * 60)

    # Visualize BC enforcement
    model = NEUFENET1D(n_nodes=n_nodes, base_channels=32, n_blocks=4)

    # Create a test input (smooth function)
    x = torch.linspace(0, 1, n_nodes)
    f = torch.sin(2*np.pi*3*x).unsqueeze(0).unsqueeze(0)

    # Forward pass
    u = model(f)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(x.numpy(), f[0, 0].numpy(), label='Input f(x)')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('f(x)')
    axes[0].set_title('Input Source Function')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(x.numpy(), u[0, 0].detach().numpy(), label='Output u(x)')
    axes[1].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[1].scatter([0, 1], [0, 0], color='red', s=100, zorder=5,
                   label='Boundary points')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('u(x)')
    axes[1].set_title('Network Output (untrained)')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('/home/tahmid/Development/FEMNET/NEUFENET/code/exp3_architecture.png', dpi=150)
    print("\nPlot saved to exp3_architecture.png")
    print(f"Boundary values: u(0)={u[0,0,0].item():.2e}, u(1)={u[0,0,-1].item():.2e}")


def experiment_4_quick_training():
    """
    Experiment 4: Quick training test

    Learn:
    - Training dynamics
    - Loss function behavior
    - Convergence speed
    """
    print("\n" + "="*80)
    print("EXPERIMENT 4: Quick Training Test")
    print("="*80)

    # Small dataset for quick training
    train_dataset = PoissonDataset(n_elements=64, k_range=(1, 5), n_samples=25)
    val_dataset = PoissonDataset(n_elements=64, k_range=(1, 5), n_samples=5)

    train_loader = DataLoader(train_dataset, batch_size=5, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=5, shuffle=False)

    # Small model
    model = NEUFENET1D(n_nodes=65, base_channels=16, n_blocks=2)
    loss_fn = NEUFENETLoss(n_elements=64, lambda_energy=0.1, lambda_data=1.0)

    # Train
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = NEUFENETTrainer(model, train_loader, val_loader, loss_fn,
                             lr=1e-3, device=device)

    print("\nQuick training (20 epochs)...")
    trainer.train(n_epochs=20, print_every=5)

    # Plot results
    fig = trainer.plot_history()
    plt.savefig('/home/tahmid/Development/FEMNET/NEUFENET/code/exp4_training.png', dpi=150)
    print("Training history saved to exp4_training.png")

    # Test predictions
    fig = visualize_predictions(model, val_dataset, n_samples=4, device=device)
    plt.savefig('/home/tahmid/Development/FEMNET/NEUFENET/code/exp4_predictions.png', dpi=150)
    print("Predictions saved to exp4_predictions.png")


def experiment_5_loss_ablation():
    """
    Experiment 5: Loss function ablation

    Learn:
    - Effect of data vs energy loss
    - Physics-informed learning
    """
    print("\n" + "="*80)
    print("EXPERIMENT 5: Loss Function Ablation")
    print("="*80)

    # Dataset
    train_dataset = PoissonDataset(n_elements=64, k_range=(1, 5), n_samples=25)
    val_dataset = PoissonDataset(n_elements=64, k_range=(1, 5), n_samples=5)

    train_loader = DataLoader(train_dataset, batch_size=5, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=5, shuffle=False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Test different loss configurations
    configs = [
        {'lambda_energy': 0.0, 'lambda_data': 1.0, 'name': 'Data only'},
        {'lambda_energy': 1.0, 'lambda_data': 0.0, 'name': 'Energy only'},
        {'lambda_energy': 0.1, 'lambda_data': 1.0, 'name': 'Balanced'},
    ]

    results = []

    for config in configs:
        print(f"\nTraining with: {config['name']}")
        print("-" * 60)

        model = NEUFENET1D(n_nodes=65, base_channels=16, n_blocks=2)
        loss_fn = NEUFENETLoss(n_elements=64,
                              lambda_energy=config['lambda_energy'],
                              lambda_data=config['lambda_data'])

        trainer = NEUFENETTrainer(model, train_loader, val_loader, loss_fn,
                                 lr=1e-3, device=device)

        trainer.train(n_epochs=30, print_every=10)

        results.append({
            'name': config['name'],
            'history': trainer.history
        })

    # Compare results
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for res in results:
        axes[0].plot(res['history']['train_loss'], label=res['name'])
        axes[1].plot(res['history']['val_loss'], label=res['name'])

    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Validation Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('/home/tahmid/Development/FEMNET/NEUFENET/code/exp5_loss_ablation.png', dpi=150)
    print("\nPlot saved to exp5_loss_ablation.png")


def experiment_6_resolution_study():
    """
    Experiment 6: Resolution transfer test

    Learn:
    - Can we train at one resolution and test at another?
    - Limitations of the approach
    """
    print("\n" + "="*80)
    print("EXPERIMENT 6: Resolution Transfer")
    print("="*80)

    print("\nThis experiment tests a key limitation:")
    print("Training at resolution N, testing at different resolutions")
    print("-" * 60)

    # Train at resolution 64
    train_res = 64
    train_dataset = PoissonDataset(n_elements=train_res, k_range=(1, 5), n_samples=25)
    val_dataset = PoissonDataset(n_elements=train_res, k_range=(1, 5), n_samples=5)

    train_loader = DataLoader(train_dataset, batch_size=5, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=5, shuffle=False)

    model = NEUFENET1D(n_nodes=train_res+1, base_channels=16, n_blocks=2)
    loss_fn = NEUFENETLoss(n_elements=train_res, lambda_energy=0.1, lambda_data=1.0)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = NEUFENETTrainer(model, train_loader, val_loader, loss_fn,
                             lr=1e-3, device=device)

    print(f"\nTraining at resolution {train_res}...")
    trainer.train(n_epochs=30, print_every=10)

    print("\nNote: Testing at different resolutions requires interpolation")
    print("This is a limitation of fixed-architecture approaches")
    print("Solution: Train separate models or use adaptive architectures")


# ==============================================================================
# Menu System
# ==============================================================================

def print_menu():
    """Print experiment menu."""
    print("\n" + "="*80)
    print("NEUFENET EXPERIMENTS")
    print("="*80)
    print("\n1. FEM Basics - Understand classical finite element method")
    print("2. Dataset Exploration - Visualize parametric PDE families")
    print("3. Architecture Test - Test network design choices")
    print("4. Quick Training - Fast training on small dataset")
    print("5. Loss Ablation - Compare data vs. physics losses")
    print("6. Resolution Study - Test resolution transfer")
    print("7. Run All Experiments")
    print("0. Exit")
    print("="*80)


def main():
    """Main experiment runner."""
    experiments = {
        '1': experiment_1_fem_basics,
        '2': experiment_2_dataset_exploration,
        '3': experiment_3_architecture_test,
        '4': experiment_4_quick_training,
        '5': experiment_5_loss_ablation,
        '6': experiment_6_resolution_study,
    }

    while True:
        print_menu()
        choice = input("\nSelect experiment (0-7): ").strip()

        if choice == '0':
            print("\nExiting...")
            break
        elif choice == '7':
            print("\nRunning all experiments...")
            for exp in experiments.values():
                exp()
            print("\nAll experiments complete!")
        elif choice in experiments:
            experiments[choice]()
        else:
            print("\nInvalid choice. Please try again.")

        input("\nPress Enter to continue...")


if __name__ == '__main__':
    main()
