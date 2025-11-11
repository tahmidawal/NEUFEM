#!/usr/bin/env python3
"""
Test TwoCube model performance on unseen test data
Usage:
    python test_two_cube_performance.py [--n-samples N] [--full-test]
"""

import argparse
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fem.fem_2d_neural import load_test_sample, solve_2d_poisson_neural, solve_2d_poisson_fem, compare_neural_fem_analytical

def test_model(n_samples=10, full_test=False, save_plots=False):
    """Test TwoCube model on unseen test data."""
    
    # Create results directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"results/two_cube_test_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    
    print("=== TwoCube Model Performance Test ===")
    print(f"Testing on {n_samples} random unseen samples...")
    print(f"Results will be saved to: {results_dir}")
    
    errors = []
    k_params_list = []
    
    for i in range(n_samples):
        # Load random test sample
        F_test, alpha_true, k_test, test_idx = load_test_sample()
        k1, k2, k3, k4 = k_test
        k_params_list.append(k_test)
        
        print(f"\nTest {i+1}/{n_samples}: sample {test_idx}, k={k_test}")
        
        # Solve with neural network
        neural_result = solve_2d_poisson_neural(N=32, k1=k1, k2=k2, k3=k3, k4=k4, verbose=False)
        
        # Solve with traditional FEM
        fem_result = solve_2d_poisson_fem(N=32, k1=k1, k2=k2, k3=k3, k4=k4, verbose=False)
        
        # Compare
        if save_plots:
            plot_path = os.path.join(results_dir, f'comparison_sample_{test_idx:03d}.png')
        else:
            plot_path = None
            
        stats = compare_neural_fem_analytical(
            neural_result, fem_result, k1, k2, k3, k4,
            title_suffix=f' (TwoCube test {test_idx})',
            save_path=plot_path
        )
        
        rel_err = stats['neural_vs_fem_rel']
        errors.append(rel_err)
        print(f"  Neural vs FEM relative error: {rel_err:.4f}%")
    
    # Summary statistics
    print("\n=== Performance Summary ===")
    print(f"Samples tested: {len(errors)}")
    print(f"Mean Neural vs FEM error: {np.mean(errors):.4f}%")
    print(f"Std deviation: {np.std(errors):.4f}%")
    print(f"Median error: {np.median(errors):.4f}%")
    print(f"Min error: {np.min(errors):.4f}%")
    print(f"Max error: {np.max(errors):.4f}%")
    print(f"95th percentile: {np.percentile(errors, 95):.4f}%")
    
    # Error distribution plot
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.hist(errors, bins=20, alpha=0.7, edgecolor='black')
    plt.xlabel('Neural vs FEM Relative Error (%)')
    plt.ylabel('Number of Samples')
    plt.title('Error Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(errors)+1), errors, 'o-', markersize=4)
    plt.xlabel('Test Sample')
    plt.ylabel('Relative Error (%)')
    plt.title('Error by Sample')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_plots:
        plt.savefig(os.path.join(results_dir, 'error_distribution.png'), dpi=150, bbox_inches='tight')
        print(f"\nError distribution plot saved to: {os.path.join(results_dir, 'error_distribution.png')}")
    else:
        plt.show()
    
    # Save results data
    results_data = {
        'errors': np.array(errors),
        'k_params': np.array(k_params_list),
        'timestamp': timestamp,
        'n_samples': n_samples,
        'mean_error': np.mean(errors),
        'std_error': np.std(errors),
        'median_error': np.median(errors),
        'min_error': np.min(errors),
        'max_error': np.max(errors),
        'percentile_95': np.percentile(errors, 95)
    }
    
    np.savez(os.path.join(results_dir, 'test_results.npz'), **results_data)
    
    # Save summary as text
    with open(os.path.join(results_dir, 'summary.txt'), 'w') as f:
        f.write(f"TwoCube Model Test Results\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Samples tested: {n_samples}\n")
        f.write(f"Mean Neural vs FEM error: {np.mean(errors):.4f}%\n")
        f.write(f"Std deviation: {np.std(errors):.4f}%\n")
        f.write(f"Median error: {np.median(errors):.4f}%\n")
        f.write(f"Min error: {np.min(errors):.4f}%\n")
        f.write(f"Max error: {np.max(errors):.4f}%\n")
        f.write(f"95th percentile: {np.percentile(errors, 95):.4f}%\n")
    
    print(f"\nAll results saved to: {results_dir}")
    return errors, k_params_list, results_dir

def test_full_test_set():
    """Test on all 150 samples in the test set."""
    
    # Create results directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"results/two_cube_full_test_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    
    print("=== Full Test Set Evaluation ===")
    print("Testing on all 150 unseen test samples...")
    print(f"Results will be saved to: {results_dir}")
    
    errors = []
    k_params_list = []
    
    for i in range(150):
        F_test, alpha_true, k_test, test_idx = load_test_sample(test_idx=i)
        k1, k2, k3, k4 = k_test
        k_params_list.append(k_test)
        
        neural_result = solve_2d_poisson_neural(N=32, k1=k1, k2=k2, k3=k3, k4=k4, verbose=False)
        fem_result = solve_2d_poisson_fem(N=32, k1=k1, k2=k2, k3=k3, k4=k4, verbose=False)
        
        stats = compare_neural_fem_analytical(
            neural_result, fem_result, k1, k2, k3, k4,
            title_suffix=f' (TwoCube test {test_idx})',
            save_path=os.path.join(results_dir, f'comparison_sample_{test_idx:03d}.png')
        )
        
        errors.append(stats['neural_vs_fem_rel'])
        
        if (i+1) % 30 == 0:
            print(f"Processed {i+1}/150 samples")
    
    print(f"\n=== Full Test Set Results ===")
    print(f"Mean Neural vs FEM error: {np.mean(errors):.4f}%")
    print(f"Std deviation: {np.std(errors):.4f}%")
    print(f"Median error: {np.median(errors):.4f}%")
    print(f"95th percentile: {np.percentile(errors, 95):.4f}%")
    
    # Save full results
    results_data = {
        'errors': np.array(errors),
        'k_params': np.array(k_params_list),
        'timestamp': timestamp,
        'n_samples': 150,
        'mean_error': np.mean(errors),
        'std_error': np.std(errors),
        'median_error': np.median(errors),
        'min_error': np.min(errors),
        'max_error': np.max(errors),
        'percentile_95': np.percentile(errors, 95)
    }
    
    np.savez(os.path.join(results_dir, 'full_test_results.npz'), **results_data)
    
    # Save summary as text
    with open(os.path.join(results_dir, 'summary.txt'), 'w') as f:
        f.write(f"TwoCube Full Test Set Results\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Samples tested: 150\n")
        f.write(f"Mean Neural vs FEM error: {np.mean(errors):.4f}%\n")
        f.write(f"Std deviation: {np.std(errors):.4f}%\n")
        f.write(f"Median error: {np.median(errors):.4f}%\n")
        f.write(f"Min error: {np.min(errors):.4f}%\n")
        f.write(f"Max error: {np.max(errors):.4f}%\n")
        f.write(f"95th percentile: {np.percentile(errors, 95):.4f}%\n")
    
    print(f"Full test results saved to: {results_dir}")
    return errors, results_dir

def main():
    parser = argparse.ArgumentParser(description='Test TwoCube model performance')
    parser.add_argument('--n-samples', type=int, default=10, 
                       help='Number of random test samples (default: 10)')
    parser.add_argument('--full-test', action='store_true',
                       help='Test on full test set (150 samples)')
    parser.add_argument('--save-plots', action='store_true',
                       help='Save plots to files instead of displaying')
    
    args = parser.parse_args()
    
    if args.full_test:
        test_full_test_set()
    else:
        test_model(n_samples=args.n_samples, save_plots=args.save_plots)

if __name__ == "__main__":
    main()
