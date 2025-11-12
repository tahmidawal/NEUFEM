#!/usr/bin/env python3
"""
U-Net Training for 2D FEM Parameter Mapping
Trains U-Net to learn F_interior -> alpha_interior mapping using spatial structure

Advantages over dense matrix approach:
1. Much fewer parameters (317K vs 924K)
2. Exploits spatial locality in FEM problems
3. Scalable to larger meshes
4. Multi-scale feature learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import glob
import json
import argparse
import sys
from datetime import datetime
import time
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import model and data loading functions
from model.unet_fem import UNetFEM2D, UNetFEMTrainer
from datasets.generate_fem_2d_dataset import load_data


def normalize_to_range(data, target_min=-1, target_max=1):
    """Normalize data to target range [target_min, target_max]."""
    data_min = data.min()
    data_max = data.max()
    
    # Avoid division by zero
    if data_max - data_min == 0:
        return data, data_min, data_max
    
    # Normalize to [0, 1] first, then scale to target range
    normalized = (data - data_min) / (data_max - data_min)
    scaled = normalized * (target_max - target_min) + target_min
    
    return scaled, data_min, data_max


def denormalize_from_range(normalized_data, original_min, original_max, target_min=-1, target_max=1):
    """Denormalize data from target range back to original range."""
    # Scale back from target range to [0, 1]
    unscaled = (normalized_data - target_min) / (target_max - target_min)
    # Scale from [0, 1] to original range
    denormalized = unscaled * (original_max - original_min) + original_min
    return denormalized


def train_epoch(model, X_train, Y_train, optimizer, criterion, batch_size=32, device='cpu'):
    """Train for one epoch."""
    model.train()
    n_samples = X_train.shape[0]
    indices = torch.randperm(n_samples)
    total_loss = 0
    num_batches = 0
    
    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        batch_indices = indices[start_idx:end_idx]
        
        x_batch = X_train[batch_indices].to(device)
        y_batch = Y_train[batch_indices].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        pred = model(x_batch)
        loss = criterion(pred, y_batch)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def validate_epoch(model, X_val, Y_val, criterion, batch_size=32, device='cpu'):
    """Validate for one epoch."""
    model.eval()
    n_samples = X_val.shape[0]
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            
            x_batch = X_val[start_idx:end_idx].to(device)
            y_batch = Y_val[start_idx:end_idx].to(device)
            
            # Forward pass
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches


def compute_relative_rmse(pred, true):
    """Compute relative RMSE."""
    mse = torch.mean((pred - true) ** 2)
    rmse = torch.sqrt(mse)
    true_rms = torch.sqrt(torch.mean(true ** 2))
    relative_rmse = rmse / (true_rms + 1e-10)
    return relative_rmse.item()


def train_unet_fem(args):
    """Main training function for U-Net FEM."""
    
    print("=== U-Net FEM Training ===")
    print(f"Model: UNetFEM2D")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Device: {args.device}")
    
    # Load dataset
    print("\nLoading dataset...")
    try:
        # Load data directly from file
        if os.path.exists(args.data_file):
            data = np.load(args.data_file)
            F_data = data['F_interior']  # Shape: (n_samples, 961)
            alpha_data = data['alpha_interior']  # Shape: (n_samples, 961)
            k_data = data['k_params']  # Shape: (n_samples, 4)
        else:
            # Use the load_data function to find latest dataset
            data = load_data()
            F_data = data['F_interior']
            alpha_data = data['alpha_interior'] 
            k_data = data['k_params']
        
        print(f"Dataset loaded: {F_data.shape[0]} samples")
        print(f"F_interior shape: {F_data.shape}")
        print(f"alpha_interior shape: {alpha_data.shape}")
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please generate dataset first using:")
        print("  python datasets/generate_fem_2d_dataset.py")
        return
    
    # Normalize data
    print("\nNormalizing data...")
    F_normalized, F_min, F_max = normalize_to_range(F_data)
    alpha_normalized, alpha_min, alpha_max = normalize_to_range(alpha_data)
    
    print(f"F range: [{F_data.min():.6f}, {F_data.max():.6f}] -> [{F_normalized.min():.6f}, {F_normalized.max():.6f}]")
    print(f"alpha range: [{alpha_data.min():.6f}, {alpha_data.max():.6f}] -> [{alpha_normalized.min():.6f}, {alpha_normalized.max():.6f}]")
    
    # Convert to tensors
    X = torch.FloatTensor(F_normalized)
    Y = torch.FloatTensor(alpha_normalized)
    
    # Train/validation split
    n_samples = X.shape[0]
    n_train = int(0.8 * n_samples)
    
    indices = torch.randperm(n_samples)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]
    
    X_train, Y_train = X[train_indices], Y[train_indices]
    X_val, Y_val = X[val_indices], Y[val_indices]
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    
    # Create model
    print(f"\nCreating U-Net model...")
    model = UNetFEM2D(interior_size=31, base_channels=args.base_channels, depth=args.depth)
    model = model.to(args.device)
    
    total_params, param_breakdown = model.get_parameter_count()
    print(f"Model parameters: {total_params:,}")
    
    # Compare with dense approach
    print("\n=== Parameter Comparison ===")
    UNetFEMTrainer.compare_parameter_counts()
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training loop
    print(f"\n=== Training Loop ===")
    train_losses = []
    val_losses = []
    train_rmses = []
    val_rmses = []
    best_val_loss = float('inf')
    best_model_state = None
    
    start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss = train_epoch(model, X_train, Y_train, optimizer, criterion, 
                                args.batch_size, args.device)
        
        # Validate
        val_loss = validate_epoch(model, X_val, Y_val, criterion, 
                                 args.batch_size, args.device)
        
        # Compute relative RMSE on both training and validation sets
        model.eval()
        with torch.no_grad():
            # Training RMSE
            train_pred = model(X_train.to(args.device))
            train_rmse = compute_relative_rmse(train_pred.cpu(), Y_train)
            
            # Validation RMSE
            val_pred = model(X_val.to(args.device))
            val_rmse = compute_relative_rmse(val_pred.cpu(), Y_val)
        
        # Update learning rate
        scheduler.step()
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        # Record metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_rmses.append(train_rmse)
        val_rmses.append(val_rmse)
        
        # Print progress - show every 5 epochs for longer training
        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            print(f"Epoch {epoch:3d}/{args.epochs} | "
                  f"Train Loss: {train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f} | "
                  f"Train Rel-RMSE: {train_rmse:.4f} | "
                  f"Val Rel-RMSE: {val_rmse:.4f} | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                  f"Time: {elapsed:.1f}s")
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    print(f"\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best validation RMSE: {min(val_rmses):.4f}")
    
    # Save model and results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"save/unet_fem_results_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(save_dir, "unet_fem_best.pth")
    torch.save({
        'model_state_dict': best_model_state,
        'model_config': {
            'interior_size': 31,
            'base_channels': args.base_channels,
            'depth': args.depth
        },
        'normalization_params': {
            'F_min': F_min,
            'F_max': F_max,
            'alpha_min': alpha_min,
            'alpha_max': alpha_max
        },
        'training_args': vars(args),
        'val_loss': best_val_loss,
        'relative_rmse': min(val_rmses),
        'total_params': total_params
    }, model_path)
    
    print(f"Model saved to: {model_path}")
    
    # Save training history
    results = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_rmses': train_rmses,
        'val_rmses': val_rmses,
        'best_val_loss': best_val_loss,
        'best_val_rmse': min(val_rmses),
        'best_train_rmse': min(train_rmses),
        'total_params': total_params,
        'training_time': time.time() - start_time
    }
    
    results_path = os.path.join(save_dir, "training_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot training curves
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    plt.subplot(1, 3, 2)
    plt.plot(train_rmses, label='Train')
    plt.plot(val_rmses, label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Relative RMSE')
    plt.title('Relative RMSE')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    plt.subplot(1, 3, 3)
    # Test prediction on a few samples
    model.eval()
    with torch.no_grad():
        test_indices = torch.randperm(len(X_val))[:100]
        X_test = X_val[test_indices].to(args.device)
        Y_test = Y_val[test_indices]
        Y_pred = model(X_test).cpu()
        
        plt.scatter(Y_test.numpy().flatten(), Y_pred.numpy().flatten(), alpha=0.5, s=1)
        min_val = min(Y_test.min(), Y_pred.min())
        max_val = max(Y_test.max(), Y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        plt.xlabel('True alpha_interior')
        plt.ylabel('Predicted alpha_interior')
        plt.title('Prediction Accuracy')
        plt.grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, "training_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"Training plots saved to: {plot_path}")
    print(f"Results saved to: {save_dir}")


def main():
    parser = argparse.ArgumentParser(description='Train U-Net for FEM parameter mapping')
    parser.add_argument('--data_file', type=str, 
                       default='data/fem_2d_dataset_1000samples_20251028_234655.npz',
                       help='Path to dataset file')
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--base_channels', type=int, default=16,
                       help='Base number of channels in U-Net')
    parser.add_argument('--depth', type=int, default=2,
                       help='Depth of U-Net (number of downsampling levels)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    train_unet_fem(args)


if __name__ == "__main__":
    main()
