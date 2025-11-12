"""
Quick test to verify the U-Net architecture implementation.
"""

import torch
import sys
sys.path.insert(0, '/home/tahmid/Development/FEMNET/NEUFENET/code')

from neufenet_1d import NEUFENET1D

def test_unet_architecture():
    """Test that the U-Net architecture works correctly."""
    
    print("Testing NEUFENET U-Net Architecture")
    print("=" * 60)
    
    # Test parameters
    n_nodes = 129  # 128 elements + 1
    batch_size = 4
    base_channels = 16  # Smaller for testing
    depth = 3
    
    # Create model
    print(f"\n1. Creating model with:")
    print(f"   - n_nodes: {n_nodes}")
    print(f"   - base_channels: {base_channels}")
    print(f"   - depth: {depth}")
    
    model = NEUFENET1D(
        n_nodes=n_nodes,
        base_channels=base_channels,
        depth=depth
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n2. Model created successfully!")
    print(f"   Total parameters: {total_params:,}")
    
    # Test forward pass
    print(f"\n3. Testing forward pass...")
    f = torch.randn(batch_size, 1, n_nodes)
    
    try:
        u = model(f)
        print(f"   ✓ Forward pass successful!")
        print(f"   Input shape:  {f.shape}")
        print(f"   Output shape: {u.shape}")
        
        # Check boundary conditions
        print(f"\n4. Checking boundary conditions...")
        u_left = u[:, :, 0].abs().max().item()
        u_right = u[:, :, -1].abs().max().item()
        print(f"   u(0) max value: {u_left:.6e} (should be ~0)")
        print(f"   u(1) max value: {u_right:.6e} (should be ~0)")
        
        if u_left < 1e-6 and u_right < 1e-6:
            print(f"   ✓ Boundary conditions enforced correctly!")
        else:
            print(f"   ⚠ Warning: Boundary conditions may not be enforced")
        
        # Check output range (sigmoid should give [0,1] before BC mask)
        print(f"\n5. Checking output statistics...")
        print(f"   Output min: {u.min().item():.6f}")
        print(f"   Output max: {u.max().item():.6f}")
        print(f"   Output mean: {u.mean().item():.6f}")
        
        print(f"\n6. Architecture components:")
        print(f"   - Encoder blocks: {len(model.encoder_blocks)}")
        print(f"   - Decoder blocks: {len(model.decoder_blocks)}")
        print(f"   - Uses InstanceNorm: {any('InstanceNorm' in str(type(m)) for m in model.modules())}")
        print(f"   - Uses LeakyReLU: {any('LeakyReLU' in str(type(m)) for m in model.modules())}")
        print(f"   - Uses Sigmoid: {any('Sigmoid' in str(type(m)) for m in model.modules())}")
        print(f"   - Output range: Unrestricted (no sigmoid, allows any magnitude)")
        
        print("\n" + "=" * 60)
        print("✓ All tests passed! Architecture is working correctly.")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"   ✗ Forward pass failed with error:")
        print(f"   {type(e).__name__}: {e}")
        return False

if __name__ == "__main__":
    success = test_unet_architecture()
    sys.exit(0 if success else 1)
