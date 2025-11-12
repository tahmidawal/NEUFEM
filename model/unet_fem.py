# -*- coding: utf-8 -*-
"""
U-Net Architecture for 2D FEM Parameter Mapping
Learns F_interior -> alpha_interior mapping using spatial structure

Inspired by NEUFENET paper but adapted for supervised learning on FEM data.
Solves parameter explosion problem while maintaining high accuracy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ConvBlock2D(nn.Module):
    """
    Convolutional block: Conv2d -> InstanceNorm2d -> LeakyReLU
    Following NEUFENET architecture choices
    """
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.norm = nn.InstanceNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class EncoderBlock2D(nn.Module):
    """
    Encoder block: ConvBlock -> ConvBlock -> Downsample
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.conv1 = ConvBlock2D(in_channels, out_channels)
        self.conv2 = ConvBlock2D(out_channels, out_channels)
        self.downsample = nn.Conv2d(out_channels, out_channels, kernel_size=2, stride=2)
    
    def forward(self, x):
        # Two convolution blocks
        x = self.conv1(x)
        x = self.conv2(x)
        skip = x  # Save for skip connection
        
        # Downsample
        x = self.downsample(x)
        
        return x, skip


class DecoderBlock2D(nn.Module):
    """
    Decoder block: Upsample -> Concatenate -> ConvBlock -> ConvBlock
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        # After concatenation, we have in_channels + skip_channels
        self.conv1 = ConvBlock2D(in_channels * 2, out_channels)
        self.conv2 = ConvBlock2D(out_channels, out_channels)
    
    def forward(self, x, skip):
        # Upsample
        x = self.upsample(x)
        
        # Handle size mismatch due to odd-sized dimensions
        if x.size() != skip.size():
            # Pad or crop to match skip connection size
            diff_h = skip.size(2) - x.size(2)
            diff_w = skip.size(3) - x.size(3)
            
            if diff_h > 0 or diff_w > 0:
                # Pad x to match skip
                pad_h = max(0, diff_h)
                pad_w = max(0, diff_w)
                x = F.pad(x, (0, pad_w, 0, pad_h))
            elif diff_h < 0 or diff_w < 0:
                # Crop x to match skip
                x = x[:, :, :skip.size(2), :skip.size(3)]
        
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Two convolution blocks
        x = self.conv1(x)
        x = self.conv2(x)
        
        return x


class UNetFEM2D(nn.Module):
    """
    U-Net for 2D FEM Parameter Mapping: F_interior -> alpha_interior
    
    Key advantages over dense matrix approach:
    1. Parameter count independent of mesh size
    2. Exploits spatial locality in FEM problems
    3. Multi-scale feature learning
    4. Scalable to larger meshes
    
    Architecture:
    - Input: F_interior reshaped to 2D grid (31x31 for 961 DOFs)
    - Output: alpha_interior reshaped from 2D grid back to vector
    - U-Net with skip connections for fine-scale features
    """
    
    def __init__(self, 
                 interior_size=31,  # 31x31 = 961 interior DOFs
                 base_channels=16,  # Reduced from 32
                 depth=2):          # Reduced from 3
        """
        Initialize U-Net for FEM parameter mapping.
        
        Args:
            interior_size: Size of interior grid (31 for 32x32 mesh)
            base_channels: Number of channels in first layer
            depth: Number of downsampling/upsampling levels
        """
        super().__init__()
        
        self.interior_size = interior_size
        self.depth = depth
        
        # Input projection: 1 channel (F_interior) -> base_channels
        self.input_conv = ConvBlock2D(1, base_channels)
        
        # Encoder path: progressively downsample and increase channels
        self.encoder_blocks = nn.ModuleList()
        channels = base_channels
        
        for i in range(depth):
            next_channels = channels * 2
            self.encoder_blocks.append(EncoderBlock2D(channels, next_channels))
            channels = next_channels
        
        # Bottleneck: process at coarsest resolution
        self.bottleneck = nn.Sequential(
            ConvBlock2D(channels, channels * 2),
            ConvBlock2D(channels * 2, channels)
        )
        
        # Decoder path: progressively upsample and decrease channels
        self.decoder_blocks = nn.ModuleList()
        
        for i in range(depth):
            next_channels = channels // 2
            self.decoder_blocks.append(DecoderBlock2D(channels, next_channels))
            channels = next_channels
        
        # Output projection: channels -> 1 (alpha_interior)
        self.output_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.InstanceNorm2d(channels // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels // 2, 1, kernel_size=3, padding=1)
            # No activation - allow full range for solution coefficients
        )
        
        # Calculate total parameters
        self.total_params = sum(p.numel() for p in self.parameters())
        
    def forward(self, F_interior):
        """
        Forward pass: F_interior -> alpha_interior using U-Net.
        
        Args:
            F_interior: Load vector for interior nodes, shape (batch, 961) or (961,)
        
        Returns:
            alpha_interior: Solution coefficients, shape (batch, 961) or (961,)
        """
        # Handle single sample
        if F_interior.dim() == 1:
            F_interior = F_interior.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        batch_size = F_interior.shape[0]
        
        # Reshape F_interior to 2D grid: (batch, 1, 31, 31)
        F_grid = F_interior.view(batch_size, 1, self.interior_size, self.interior_size)
        
        # Initial convolution
        x = self.input_conv(F_grid)
        
        # Encoder path: downsample and save skip connections
        skip_connections = []
        for encoder in self.encoder_blocks:
            x, skip = encoder(x)
            skip_connections.append(skip)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder path: upsample and use skip connections
        for decoder, skip in zip(self.decoder_blocks, reversed(skip_connections)):
            x = decoder(x, skip)
        
        # Output projection
        alpha_grid = self.output_conv(x)
        
        # Reshape back to vector: (batch, 961)
        alpha_interior = alpha_grid.view(batch_size, -1)
        
        return alpha_interior.squeeze(0) if squeeze_output else alpha_interior
    
    def get_parameter_count(self):
        """Get detailed parameter count breakdown."""
        total = 0
        breakdown = {}
        
        for name, module in self.named_modules():
            if len(list(module.children())) == 0:  # Leaf modules only
                params = sum(p.numel() for p in module.parameters())
                if params > 0:
                    breakdown[name] = params
                    total += params
        
        return total, breakdown


class UNetFEMTrainer:
    """
    Training utilities for U-Net FEM model
    """
    
    @staticmethod
    def reshape_fem_data_for_unet(F_interior, alpha_interior, interior_size=31):
        """
        Reshape FEM vectors for U-Net training.
        
        Args:
            F_interior: Load vectors, shape (n_samples, 961)
            alpha_interior: Solution coefficients, shape (n_samples, 961)
            interior_size: Grid size (31 for 961 DOFs)
        
        Returns:
            F_grid: Reshaped load vectors, shape (n_samples, 1, 31, 31)
            alpha_grid: Reshaped solutions, shape (n_samples, 1, 31, 31)
        """
        n_samples = F_interior.shape[0]
        
        # Reshape to 2D grids
        F_grid = F_interior.view(n_samples, 1, interior_size, interior_size)
        alpha_grid = alpha_interior.view(n_samples, 1, interior_size, interior_size)
        
        return F_grid, alpha_grid
    
    @staticmethod
    def compare_parameter_counts():
        """
        Compare parameter counts: Dense vs U-Net approaches
        """
        print("=== Parameter Count Comparison ===")
        
        # Current dense approach (worst case: 1x961 shape)
        dense_params_worst = 1*1 + 961*961 + 961  # W1 + W2 + bias
        
        # Current dense approach (best case: 31x31 shape)  
        dense_params_best = 31*31 + 31*31 + 961  # W1 + W2 + bias
        
        # U-Net approach
        unet_model = UNetFEM2D(interior_size=31, base_channels=16, depth=2)
        unet_params, _ = unet_model.get_parameter_count()
        
        print(f"Dense Matrix (1×961):   {dense_params_worst:,} parameters")
        print(f"Dense Matrix (31×31):   {dense_params_best:,} parameters") 
        print(f"U-Net Architecture:     {unet_params:,} parameters")
        
        print(f"\nReduction vs worst case: {dense_params_worst/unet_params:.1f}x")
        print(f"Reduction vs best case:  {dense_params_best/unet_params:.1f}x")
        
        return {
            'dense_worst': dense_params_worst,
            'dense_best': dense_params_best,
            'unet': unet_params
        }


# Example usage and testing
if __name__ == "__main__":
    print("=== U-Net FEM Architecture Test ===")
    
    # Compare parameter counts
    param_comparison = UNetFEMTrainer.compare_parameter_counts()
    
    # Test model
    model = UNetFEM2D(interior_size=31, base_channels=16, depth=2)
    
    # Test forward pass
    print(f"\n=== Forward Pass Test ===")
    F_test = torch.randn(5, 961)  # Batch of 5 samples
    alpha_pred = model(F_test)
    
    print(f"Input shape: {F_test.shape}")
    print(f"Output shape: {alpha_pred.shape}")
    print(f"Model parameters: {model.total_params:,}")
    
    # Test single sample
    F_single = torch.randn(961)
    alpha_single = model(F_single)
    print(f"Single sample - Input: {F_single.shape}, Output: {alpha_single.shape}")
    
    print("\n✅ U-Net FEM model ready for training!")
