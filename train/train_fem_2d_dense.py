#!/usr/bin/env python3
"""
Dense Matrix Learning for 2D FEM F_interior -> alpha_interior Mapping
Adapted from spMV-ML to learn the mapping between F_interior and alpha_interior vectors
from 2D Poisson FEM problems with varying k parameters
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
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
from model.two_matrix import DenseSpMV_TwoMatrix
from model.two_cube import DenseSpMV_TwoCube
from datasets.generate_fem_2d_dataset import load_data


def find_optimal_shapes(dim=961):
    """Find all valid matrix shapes for reshaping."""
    shapes = []
    for m in range(2, int(np.sqrt(dim)) + 1):
        if dim % m == 0:
            n = dim // m
            shapes.append((m, n))
    return shapes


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


def evaluate(model, X_val, Y_val, criterion, normalization_params, device='cpu'):
    """Evaluate the model with both absolute and relative errors."""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        # Process in batches for memory efficiency
        batch_size = 50
        n_samples = X_val.shape[0]
        
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            
            x_batch = X_val[start_idx:end_idx].to(device)
            y_batch = Y_val[start_idx:end_idx].to(device)
            
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            
            total_loss += loss.item() * (end_idx - start_idx)
            
            # Store predictions and targets for relative error calculation
            all_predictions.append(pred.cpu())
            all_targets.append(y_batch.cpu())
    
    # Compute relative errors on denormalized data
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Denormalize predictions and targets to original scale
    pred_denorm = denormalize_from_range(all_predictions.numpy(), 
                                       normalization_params['alpha_min'], 
                                       normalization_params['alpha_max'])
    target_denorm = denormalize_from_range(all_targets.numpy(), 
                                         normalization_params['alpha_min'], 
                                         normalization_params['alpha_max'])
    
    # Relative RMSE on original scale
    mse_denorm = np.mean((pred_denorm - target_denorm)**2)
    target_rms_denorm = np.sqrt(np.mean(target_denorm**2))
    relative_rmse = np.sqrt(mse_denorm) / target_rms_denorm
    
    # Mean relative error per sample on original scale
    sample_relative_errors = np.sqrt(np.mean((pred_denorm - target_denorm)**2, axis=1)) / np.sqrt(np.mean(target_denorm**2, axis=1))
    mean_relative_error = np.mean(sample_relative_errors)
    
    abs_mse = total_loss / n_samples
    
    return abs_mse, relative_rmse, mean_relative_error


def benchmark_inference_speed(model, X_val, device='cpu', num_runs=100):
    """Benchmark inference speed."""
    model.eval()
    x_sample = X_val[:10].to(device)  # Use 10 samples
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_sample)
    
    # Benchmark
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(x_sample)
    
    torch.cuda.synchronize() if device == 'cuda' else None
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_runs
    throughput = 10 / avg_time  # samples per second
    
    return avg_time * 1000, throughput  # ms, samples/sec


def main():
    parser = argparse.ArgumentParser(description='Train Dense Matrix SpMV models')
    parser.add_argument('--model', type=str, default='two_matrix', 
                       choices=['two_matrix', 'two_cube'])
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--matrix-shape', type=str, default='auto',
                       help='Matrix shape as "m,n" or "auto" to try multiple')
    
    parser.add_argument('--rank', type=int, default=2)
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print("Using device: {}".format(device))
    
    # Load data
    data_tuple = load_data()
    if len(data_tuple) == 7:
        X_train, Y_train, X_val, Y_val, X_test, Y_test, normalization_params = data_tuple
    else:
        X_train, Y_train, X_val, Y_val, normalization_params = data_tuple
    
    # Find valid matrix shapes
    valid_shapes = find_optimal_shapes(961)
    print("\nValid matrix shapes for 961-dim vector: {}".format(valid_shapes))
    
    # Determine shapes to try
    if args.matrix_shape == 'auto':
        # 961 = 31 * 31, so we have limited options
        # Let's try the most promising shapes
        shapes_to_try = valid_shapes[:min(3, len(valid_shapes))]  # Try first 3 shapes or all if fewer
    else:
        m, n = map(int, args.matrix_shape.split(','))
        shapes_to_try = [(m, n)]
    
    # Determine models to train
    model_types = [args.model]
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"save/dense_spmv_results_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    
    all_results = {}
    
    print("\n" + "="*80)
    print("TRAINING DENSE MATRIX MODELS FOR SPMV")
    print("="*80)
    
    for model_type in model_types:
        for shape in shapes_to_try:
            print("\n" + "="*60)
            print("Training {} model with shape {}".format(model_type, shape))
            print("="*60)
            
            # Create model
            if model_type == 'two_matrix':
                model = DenseSpMV_TwoMatrix(vector_dim=961, matrix_shape=shape)
            else:
                model = DenseSpMV_TwoCube(vector_dim=961, matrix_shape=shape, rank=args.rank)
            
            model = model.to(device)
            
            print("Model parameters: {:,}".format(model.total_params))
            print("Note: This is for 2D FEM F_interior -> alpha_interior mapping")
            print("Vector dimension: 961 (interior DOFs)")
            
            # Training setup
            criterion = nn.MSELoss()
            optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
            
            # Training loop
            train_losses = []
            val_losses = []
            best_val_loss = float('inf')
            best_relative_rmse = float('inf')
            
            for epoch in range(args.epochs):
                train_loss = train_epoch(model, X_train, Y_train, optimizer, criterion, 
                                       args.batch_size, device)
                val_loss, rel_rmse, mean_rel_error = evaluate(model, X_val, Y_val, criterion, normalization_params, device)
                
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_relative_rmse = rel_rmse
                    # Save model
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'model_type': model_type,
                        'matrix_shape': shape,
                        'rank': args.rank if model_type == 'two_cube' else None,
                        'val_loss': val_loss,
                        'relative_rmse': rel_rmse,
                        'mean_relative_error': mean_rel_error,
                        'epoch': epoch,
                        'normalization_params': normalization_params
                    }, os.path.join(save_dir, '{}_{}x{}_best.pth'.format(model_type, shape[0], shape[1])))
                
                scheduler.step()
                
                if (epoch + 1) % 30 == 0:
                    print("Epoch {}/{}: Train={:.6f}, Val={:.6f}, RelRMSE={:.4f}%, Best={:.6f}".format(
                        epoch+1, args.epochs, train_loss, val_loss, rel_rmse*100, best_val_loss))
            
            # Benchmark inference speed
            inference_time, throughput = benchmark_inference_speed(model, X_val, device)
            
            # Store results
            result_key = "{}_{}x{}".format(model_type, shape[0], shape[1])
            all_results[result_key] = {
                'model_type': model_type,
                'matrix_shape': shape,
                'parameters': model.total_params,
                'best_val_loss': best_val_loss,
                'best_relative_rmse': best_relative_rmse,
                'final_train_loss': train_losses[-1],
                'inference_time_ms': inference_time,
                'throughput_samples_per_sec': throughput,
                'train_losses': train_losses,
                'val_losses': val_losses
            }
            
            print("\nResults for {} with shape {}:".format(model_type, shape))
            print("  Best validation MSE: {:.6f}".format(best_val_loss))
            print("  Best relative RMSE: {:.4f}%".format(best_relative_rmse * 100))
            print("  Inference time: {:.2f} ms".format(inference_time))
            print("  Throughput: {:.0f} samples/sec".format(throughput))
    
    # Save all results (convert numpy types to Python types for JSON serialization)
    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, tuple):
            return tuple(convert_numpy_types(item) for item in obj)
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        else:
            return obj
    
    results_for_json = {}
    for k, v in all_results.items():
        results_for_json[k] = {}
        for kk, vv in v.items():
            if kk not in ['train_losses', 'val_losses']:
                results_for_json[k][kk] = convert_numpy_types(vv)
    
    with open(os.path.join(save_dir, 'all_results.json'), 'w') as f:
        json.dump(results_for_json, f, indent=2)
    
    # Create comparison plot
    create_comparison_plot(all_results, save_dir)
    
    print("\n" + "="*80)
    print("FINAL COMPARISON")
    print("="*80)
    
    # Sort by validation loss
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['best_val_loss'])
    
    print("\nModel Rankings (by validation MSE):")
    print("{:<5} {:<25} {:<12} {:<12} {:<10} {:<12}".format('Rank', 'Model', 'Val MSE', 'Rel RMSE%', 'Params', 'Speed (ms)'))
    print("-" * 80)
    
    for i, (key, res) in enumerate(sorted_results[:5], 1):
        rel_rmse_pct = res.get('best_relative_rmse', 0) * 100
        print("{:<5} {:<25} {:<12.6f} {:<12.4f} {:<10,} {:<12.2f}".format(
            i, key, res['best_val_loss'], rel_rmse_pct, res['parameters'], res['inference_time_ms']))
    
    best_model = sorted_results[0][1]
    print("\nBest Dense Model:")
    print("  MSE: {:.6f}".format(best_model['best_val_loss']))
    print("  Relative RMSE: {:.4f}%".format(best_model.get('best_relative_rmse', 0) * 100))
    print("  Parameters: {:,}".format(best_model['parameters']))
    print("  Matrix shape: {}".format(best_model['matrix_shape']))
    
    print("\nAll results saved to: {}".format(save_dir))


def create_comparison_plot(all_results, save_dir):
    """Create comparison plots for all models."""
    if not all_results:
        print("No results to plot.")
        return
    
    # Extract timestamp from save_dir for plot filename
    timestamp = save_dir.split('_')[-1]  # Extract timestamp from directory name
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    # Prepare data
    model_names = list(all_results.keys())
    val_losses = [all_results[name]['best_val_loss'] for name in model_names]
    rel_rmses = [all_results[name].get('best_relative_rmse', 0) for name in model_names]
    params = [all_results[name]['parameters'] for name in model_names]
    speeds = [all_results[name]['inference_time_ms'] for name in model_names]
    
    # Plot 1: Validation Loss
    ax1 = axes[0]
    bars1 = ax1.bar(model_names, val_losses, color='skyblue', alpha=0.7)
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Validation MSE')
    ax1.set_title('Validation Loss Comparison')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars1, val_losses):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.6f}', ha='center', va='bottom')
    
    # Plot 2: Relative RMSE
    ax2 = axes[1]
    bars2 = ax2.bar(model_names, [rmse*100 for rmse in rel_rmses], color='lightcoral', alpha=0.7)
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Relative RMSE (%)')
    ax2.set_title('Relative RMSE Comparison')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars2, [rmse*100 for rmse in rel_rmses]):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}%', ha='center', va='bottom')
    
    # Plot 3: Parameter Count
    ax3 = axes[2]
    bars3 = ax3.bar(model_names, params, color='lightgreen', alpha=0.7)
    ax3.set_xlabel('Model')
    ax3.set_ylabel('Number of Parameters')
    ax3.set_title('Model Size Comparison')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars3, params):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:,}', ha='center', va='bottom')
    
    # Plot 4: Speed vs Accuracy
    ax4 = axes[3]
    scatter = ax4.scatter(speeds, val_losses, s=100, alpha=0.7, c=params, cmap='viridis')
    ax4.set_xlabel('Inference Time (ms)')
    ax4.set_ylabel('Validation MSE')
    ax4.set_title('Speed vs Accuracy Trade-off')
    ax4.grid(True, alpha=0.3)
    
    # Add colorbar for parameter count
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('Number of Parameters')
    
    # Add model labels to scatter plot
    for i, name in enumerate(model_names):
        ax4.annotate(name, (speeds[i], val_losses[i]), fontsize=8, ha='center')
    
    plt.suptitle('Dense Matrix Models for 2D FEM F_interior -> alpha_interior Mapping', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(os.path.join('plots/training', f'comparison_plots_{timestamp}.png'), dpi=150, bbox_inches='tight')
    
    print("Comparison plots saved to: {}".format(os.path.join('plots/training', f'comparison_plots_{timestamp}.png')))


if __name__ == "__main__":
    main()
