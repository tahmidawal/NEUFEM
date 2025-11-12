"""
NEUFENET: Neural Finite Element Network for 1D Poisson Equation
================================================================

This implementation follows the methodology from the NEUFENET paper for solving
parametric 1D Poisson equations using a mesh-based neural network approach.

Problem Setup:
--------------
We solve: -u''(x) = f(x) on [0,1] with u(0) = u(1) = 0

Source function: f(x; k1, k2) = sin(2π k1 x) + sin(2π k2 x)
where k1, k2 ∈ {1, 2, ..., 20} are parameters

This creates 20 × 20 = 400 different PDE instances for training.

Key Concepts from Paper:
------------------------
1. Input: Discretized source function f on mesh
2. Output: Discretized solution u on mesh
3. Network learns the discrete PDE operator: f → u
4. Architecture: U-Net style with residual connections
5. Loss: FEM-based energy functional (Galerkin method)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from typing import Tuple, List
import time


# ==============================================================================
# PART 1: FINITE ELEMENT METHOD FOUNDATIONS
# ==============================================================================

class FEM1D:
    """
    Finite Element Method solver for 1D Poisson equation.

    This class implements classical FEM with linear basis functions (hat functions).
    We use this to:
    1. Generate ground truth solutions for training
    2. Understand the weak formulation used in NEUFENET

    Weak Formulation (Galerkin):
    Find u ∈ V such that B(u, v) = L(v) for all v ∈ V

    where:
        B(u, v) = ∫ u'(x) v'(x) dx     (bilinear form - stiffness)
        L(v) = ∫ f(x) v(x) dx          (linear form - load)
        V = {v ∈ H¹(0,1) : v(0) = v(1) = 0}  (function space with BCs)
    """

    def __init__(self, n_elements: int):
        """
        Initialize FEM solver.

        Args:
            n_elements: Number of elements (mesh resolution)
                       Total nodes = n_elements + 1
        """
        self.n_elements = n_elements
        self.n_nodes = n_elements + 1

        # Create mesh: uniformly spaced points in [0, 1]
        self.x = np.linspace(0, 1, self.n_nodes)
        self.h = 1.0 / n_elements  # Element size

        # Build stiffness matrix K such that K_ij = ∫ φ'_i φ'_j dx
        self.K = self._build_stiffness_matrix()

    def _build_stiffness_matrix(self) -> np.ndarray:
        """
        Build the global stiffness matrix for linear finite elements.

        For linear elements (hat functions), the element stiffness matrix is:
            K_elem = (1/h) * [[1, -1],
                              [-1, 1]]

        This represents ∫ φ'_i φ'_j dx over one element.

        Assembly process:
        - Loop over elements
        - Add element contributions to global matrix
        - Apply boundary conditions (remove first and last rows/columns)

        Returns:
            K: Stiffness matrix of shape (n_nodes-2, n_nodes-2)
               Reduced size because boundary nodes are fixed at 0
        """
        n = self.n_nodes
        K_full = np.zeros((n, n))

        # Element stiffness matrix for linear basis functions
        K_elem = (1.0 / self.h) * np.array([[1, -1],
                                             [-1, 1]])

        # Assemble global stiffness matrix
        for i in range(self.n_elements):
            # Global node indices for this element
            nodes = [i, i + 1]

            # Add element contribution to global matrix
            for local_i in range(2):
                for local_j in range(2):
                    global_i = nodes[local_i]
                    global_j = nodes[local_j]
                    K_full[global_i, global_j] += K_elem[local_i, local_j]

        # Apply homogeneous Dirichlet BCs: remove first and last node
        # u[0] = 0, u[-1] = 0 are enforced, so we solve for interior nodes only
        K = K_full[1:-1, 1:-1]

        return K

    def _build_load_vector(self, f_values: np.ndarray) -> np.ndarray:
        """
        Build load vector from source function values.

        For linear elements with midpoint quadrature:
            L_i = ∫ f(x) φ_i(x) dx ≈ f_i * h

        More accurate: use trapezoidal rule
            L_i = h * (f_i + contributions from neighboring elements)

        Args:
            f_values: Source function evaluated at mesh nodes, shape (n_nodes,)

        Returns:
            L: Load vector for interior nodes, shape (n_nodes-2,)
        """
        n = self.n_nodes
        L_full = np.zeros(n)

        # Use trapezoidal rule for integration
        # For node i, it appears in elements [i-1, i] and [i, i+1]
        for i in range(self.n_elements):
            # Contribution from element [i, i+1]
            # ∫ f φ_i dx ≈ h/2 * f_i (left node contribution)
            # ∫ f φ_{i+1} dx ≈ h/2 * f_{i+1} (right node contribution)
            L_full[i] += self.h / 2 * f_values[i]
            L_full[i + 1] += self.h / 2 * f_values[i + 1]

        # Extract interior nodes (boundary nodes have zero contribution)
        L = L_full[1:-1]

        return L

    def solve(self, f_values: np.ndarray) -> np.ndarray:
        """
        Solve -u'' = f with u(0) = u(1) = 0.

        Steps:
        1. Build load vector L from f
        2. Solve K * u_interior = L
        3. Add boundary values (0) to get full solution

        Args:
            f_values: Source function at mesh nodes, shape (n_nodes,)

        Returns:
            u: Solution at all nodes, shape (n_nodes,)
        """
        # Build load vector
        L = self._build_load_vector(f_values)

        # Solve for interior nodes
        u_interior = np.linalg.solve(self.K, L)

        # Add boundary conditions
        u = np.zeros(self.n_nodes)
        u[1:-1] = u_interior
        u[0] = 0.0  # Left BC
        u[-1] = 0.0  # Right BC

        return u

    def compute_energy(self, u: np.ndarray, f: np.ndarray) -> float:
        """
        Compute the energy functional (Galerkin residual).

        Energy = (1/2) * B(u, u) - L(u)
                = (1/2) * ∫ (u')² dx - ∫ f u dx

        For the exact solution, this is minimized.
        This is the natural loss function for NEUFENET!

        Args:
            u: Solution values at nodes
            f: Source function values at nodes

        Returns:
            energy: Energy functional value
        """
        # B(u, u) = u^T K u (stiffness contribution)
        u_interior = u[1:-1]
        stiffness_term = 0.5 * u_interior @ self.K @ u_interior

        # L(u) = ∫ f u dx (load contribution)
        L = self._build_load_vector(f)
        load_term = L @ u_interior

        energy = stiffness_term - load_term

        return energy


# ==============================================================================
# PART 2: DATA GENERATION
# ==============================================================================

class PoissonDataset(Dataset):
    """
    Dataset of parametric Poisson problems.

    Each sample consists of:
    - Input: Source function f(x; k1, k2) discretized on mesh
    - Output: FEM solution u(x) discretized on mesh
    - Parameters: (k1, k2) used to generate this instance

    The parametric source function is:
        f(x; k1, k2) = sin(2π k1 x) + sin(2π k2 x)

    This creates a family of PDEs parameterized by (k1, k2).
    """

    def __init__(self,
                 n_elements: int,
                 k_range: Tuple[int, int] = (1, 20),
                 n_samples: int = None):
        """
        Generate dataset of Poisson problems.

        Args:
            n_elements: Mesh resolution (number of elements)
            k_range: Range of frequency parameters (k_min, k_max)
            n_samples: Number of samples to generate.
                      If None, generates all combinations of k1, k2
        """
        self.n_elements = n_elements
        self.n_nodes = n_elements + 1
        self.x = np.linspace(0, 1, self.n_nodes)

        # Create FEM solver
        self.fem = FEM1D(n_elements)

        # Generate parameter combinations
        k_min, k_max = k_range
        k_values = np.arange(k_min, k_max + 1)

        if n_samples is None:
            # Generate all combinations
            k1_grid, k2_grid = np.meshgrid(k_values, k_values)
            self.k1_list = k1_grid.flatten()
            self.k2_list = k2_grid.flatten()
        else:
            # Random sampling
            self.k1_list = np.random.choice(k_values, size=n_samples)
            self.k2_list = np.random.choice(k_values, size=n_samples)

        # Pre-generate all solutions
        self.f_data = []
        self.u_data = []

        print(f"Generating {len(self.k1_list)} PDE solutions at resolution {n_elements}...")
        start_time = time.time()

        for k1, k2 in zip(self.k1_list, self.k2_list):
            f = self._source_function(k1, k2)
            u = self.fem.solve(f)

            self.f_data.append(f)
            self.u_data.append(u)

        elapsed = time.time() - start_time
        print(f"Dataset generated in {elapsed:.2f} seconds")

        # Convert to numpy arrays
        self.f_data = np.array(self.f_data)  # Shape: (n_samples, n_nodes)
        self.u_data = np.array(self.u_data)  # Shape: (n_samples, n_nodes)

    def _source_function(self, k1: int, k2: int) -> np.ndarray:
        """
        Evaluate source function f(x; k1, k2) = sin(2π k1 x) + sin(2π k2 x).

        Args:
            k1, k2: Frequency parameters

        Returns:
            f: Source function values at mesh points, shape (n_nodes,)
        """
        f = np.sin(2 * np.pi * k1 * self.x) + np.sin(2 * np.pi * k2 * self.x)
        return f

    def __len__(self) -> int:
        return len(self.k1_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single training sample.

        Returns:
            f: Source function, shape (1, n_nodes) - channel dimension for Conv1d
            u: Solution, shape (1, n_nodes)
        """
        f = torch.FloatTensor(self.f_data[idx]).unsqueeze(0)  # Add channel dim
        u = torch.FloatTensor(self.u_data[idx]).unsqueeze(0)

        return f, u


# ==============================================================================
# PART 3: NEUFENET ARCHITECTURE
# ==============================================================================

class ConvBlock1D(nn.Module):
    """
    Convolutional block for U-Net: Conv → InstanceNorm → LeakyReLU.
    
    This is the basic building block used in the NEUFENET U-Net architecture
    as specified in the paper (Section 4.1).
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.norm = nn.InstanceNorm1d(out_channels)
        self.activation = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class EncoderBlock1D(nn.Module):
    """
    Encoder block for U-Net: ConvBlock → ConvBlock → Downsample.
    
    The encoder captures multi-scale features by progressively
    downsampling the input while increasing channel depth.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        self.conv1 = ConvBlock1D(in_channels, out_channels)
        self.conv2 = ConvBlock1D(out_channels, out_channels)
        self.downsample = nn.Conv1d(out_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x):
        # Two convolution blocks
        x = self.conv1(x)
        x = self.conv2(x)
        skip = x  # Save for skip connection
        
        # Downsample
        x = self.downsample(x)
        
        return x, skip


class DecoderBlock1D(nn.Module):
    """
    Decoder block for U-Net: Upsample → Concatenate → ConvBlock → ConvBlock.
    
    The decoder reconstructs the solution at the original resolution
    while incorporating skip connections from the encoder.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        self.upsample = nn.ConvTranspose1d(in_channels, in_channels, kernel_size=2, stride=2)
        # After concatenation, we have in_channels + skip_channels
        self.conv1 = ConvBlock1D(in_channels * 2, out_channels)
        self.conv2 = ConvBlock1D(out_channels, out_channels)

    def forward(self, x, skip):
        # Upsample
        x = self.upsample(x)
        
        # Handle size mismatch due to odd-sized dimensions
        # If upsampled x is smaller than skip, pad it
        # If upsampled x is larger than skip, crop it
        if x.size(2) != skip.size(2):
            diff = skip.size(2) - x.size(2)
            if diff > 0:
                # Pad x to match skip
                x = F.pad(x, (0, diff))
            else:
                # Crop x to match skip
                x = x[:, :, :skip.size(2)]
        
        # Concatenate with skip connection from encoder
        x = torch.cat([x, skip], dim=1)
        
        # Two convolution blocks
        x = self.conv1(x)
        x = self.conv2(x)
        
        return x


class NEUFENET1D(nn.Module):
    """
    NEUFENET: Neural Finite Element Network for 1D problems.

    Architecture Philosophy (from paper):
    -------------------------------------
    Unlike PINNs that learn x → u(x), NEUFENET learns the operator f → u.
    This is more aligned with how we think about PDEs in practice.

    Network Structure (Section 4.1 of paper):
    -----------------------------------------
    U-Net architecture with:
    1. Encoder: Downsampling path to capture multi-scale features of f(x)
       - Multiple encoder blocks with Conv → InstanceNorm → LeakyReLU
       - Progressively downsample spatial resolution and increase channels
    2. Bottleneck: Process features at coarsest resolution
    3. Decoder: Upsampling path to reconstruct u(x)
       - Multiple decoder blocks with Upsample → Concatenate → Conv
       - Skip connections from encoder preserve fine-scale information
    4. Output: Final convolution with Sigmoid activation

    Key Design Choices from Paper:
    ------------------------------
    - InstanceNorm (not BatchNorm) for normalization
    - LeakyReLU activation for intermediate layers
    - Sigmoid activation for output layer
    - U-Net skip connections (concatenation, not addition)
    - Downsampling/upsampling for multi-scale feature learning
    """

    def __init__(self,
                 n_nodes: int,
                 base_channels: int = 32,
                 depth: int = 3):
        """
        Initialize NEUFENET with U-Net architecture.

        Args:
            n_nodes: Number of mesh nodes (spatial resolution)
            base_channels: Number of channels in first layer
            depth: Number of downsampling/upsampling levels (default: 3)
        """
        super().__init__()

        self.n_nodes = n_nodes
        self.depth = depth

        # Input projection: 1 channel (source f) → base_channels
        self.input_conv = ConvBlock1D(1, base_channels)

        # Encoder path: progressively downsample and increase channels
        self.encoder_blocks = nn.ModuleList()
        channels = base_channels
        
        for i in range(depth):
            next_channels = channels * 2
            self.encoder_blocks.append(EncoderBlock1D(channels, next_channels))
            channels = next_channels

        # Bottleneck: process at coarsest resolution
        self.bottleneck = nn.Sequential(
            ConvBlock1D(channels, channels * 2),
            ConvBlock1D(channels * 2, channels)
        )

        # Decoder path: progressively upsample and decrease channels
        self.decoder_blocks = nn.ModuleList()
        
        for i in range(depth):
            next_channels = channels // 2
            self.decoder_blocks.append(DecoderBlock1D(channels, next_channels))
            channels = next_channels

        # Output projection: channels → 1 (solution u)
        # Note: Paper mentions Sigmoid for 2D/3D heterogeneous media problems
        # For general Poisson equation, we use raw output to allow full range
        self.output_conv = nn.Sequential(
            nn.Conv1d(channels, channels // 2, kernel_size=3, padding=1),
            nn.InstanceNorm1d(channels // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(channels // 2, 1, kernel_size=3, padding=1)
            # No sigmoid - allows network to represent solutions of any magnitude
        )

        # Learnable parameter to enforce boundary conditions
        # We'll multiply output by (x)(1-x) to ensure u(0)=u(1)=0
        self.register_buffer('bc_mask', self._create_bc_mask())

    def _create_bc_mask(self) -> torch.Tensor:
        """
        Create mask to enforce homogeneous Dirichlet BCs.

        Mask = x * (1 - x) ensures that:
        - At x=0: mask=0, so u(0)=0
        - At x=1: mask=0, so u(1)=0
        - Interior: mask>0, so network can learn freely

        This is a key trick from the paper: exact BC enforcement!
        """
        x = torch.linspace(0, 1, self.n_nodes)
        mask = x * (1 - x)
        return mask.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, n_nodes)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: f → u using U-Net architecture.

        Args:
            f: Source function, shape (batch, 1, n_nodes)

        Returns:
            u: Solution, shape (batch, 1, n_nodes)
        """
        # Initial convolution
        x = self.input_conv(f)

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

        # Output projection with sigmoid
        u = self.output_conv(x)

        # Enforce boundary conditions: u = u_network * mask
        # This guarantees u(0) = u(1) = 0 exactly!
        # Note: Since sigmoid outputs [0,1], we need to scale appropriately
        # The mask will enforce BCs while allowing the network to learn the interior
        u = u * self.bc_mask

        return u


# ==============================================================================
# PART 4: PHYSICS-INFORMED LOSS FUNCTION
# ==============================================================================

class NEUFENETLoss(nn.Module):
    """
    Physics-informed loss function based on Galerkin weak form.

    Key Insight from Paper (Section 3.2, Equation 11):
    --------------------------------------------------
    NEUFENET is a DATA-FREE method. The loss is the energy functional
    from the variational formulation:

        J(u) = (1/2) B(u, u) - L(u)
             = (1/2) ∫ (u')² dx - ∫ f u dx

    Why this is revolutionary:
    -------------------------
    1. No paired training data required (data-free)
    2. Physically meaningful: Measures energy minimization
    3. Mesh-aware: Uses discrete derivatives consistent with FEM
    4. Convergence guarantee: Minimizing energy → convergent solution
    5. Can train on the PDE alone without ground truth solutions

    The paper (Section 1) explicitly states:
    "Our work in this paper follows the latter data-free approach."
    """

    def __init__(self,
                 n_elements: int,
                 use_supervised: bool = False):
        """
        Initialize loss function.

        Args:
            n_elements: Mesh resolution
            use_supervised: If True, also compute MSE for monitoring (not used in loss)
        """
        super().__init__()

        self.n_elements = n_elements
        self.n_nodes = n_elements + 1
        self.h = 1.0 / n_elements  # Element size
        self.use_supervised = use_supervised

        # Build stiffness matrix for energy computation
        fem = FEM1D(n_elements)
        K = fem.K  # Interior nodes only
        self.register_buffer('K', torch.FloatTensor(K))

    def compute_energy(self,
                      u: torch.Tensor,
                      f: torch.Tensor) -> torch.Tensor:
        """
        Compute Galerkin energy functional.

        Energy = (1/2) u^T K u - f^T M u

        where:
            K = stiffness matrix (∫ φ'_i φ'_j dx)
            M = mass matrix (∫ φ_i φ_j dx), approximated by quadrature

        Args:
            u: Predicted solution, shape (batch, 1, n_nodes)
            f: Source function, shape (batch, 1, n_nodes)

        Returns:
            energy: Scalar energy value (mean over batch)
        """
        batch_size = u.shape[0]

        # Extract interior nodes (boundary nodes are 0)
        u_interior = u[:, 0, 1:-1]  # Shape: (batch, n_nodes-2)
        f_interior = f[:, 0, 1:-1]

        # Stiffness term: (1/2) u^T K u
        # Vectorized computation over batch
        stiffness_term = 0.5 * torch.sum(u_interior * (u_interior @ self.K.T), dim=1)

        # Load term: ∫ f u dx ≈ h * Σ f_i u_i (trapezoidal rule)
        # More accurate: use mass matrix, but this is simpler
        load_term = self.h * torch.sum(f_interior * u_interior, dim=1)

        # Energy functional
        energy = stiffness_term - load_term

        return energy.mean()  # Average over batch

    def forward(self,
                u_pred: torch.Tensor,
                f: torch.Tensor,
                u_true: torch.Tensor = None) -> Tuple[torch.Tensor, dict]:
        """
        Compute loss (data-free energy functional).

        Args:
            u_pred: Predicted solution, shape (batch, 1, n_nodes)
            f: Source function, shape (batch, 1, n_nodes)
            u_true: Ground truth solution (optional, only for monitoring), shape (batch, 1, n_nodes)

        Returns:
            loss: Energy functional (scalar)
            metrics: Dictionary of loss components
        """
        # Energy functional: This is the ONLY loss term (data-free approach)
        energy_loss = self.compute_energy(u_pred, f)
        
        # Total loss is just the energy (as per paper Equation 21)
        total_loss = energy_loss

        # Metrics for logging
        metrics = {
            'total_loss': total_loss.item(),
            'energy_loss': energy_loss.item()
        }
        
        # Optionally compute relative L2 error for monitoring (NOT used in loss)
        if self.use_supervised and u_true is not None:
            # Relative L2 error: ||u_pred - u_true||_L2 / ||u_true||_L2
            diff = u_pred - u_true
            l2_error = torch.sqrt(torch.mean(diff ** 2))
            l2_norm_true = torch.sqrt(torch.mean(u_true ** 2))
            relative_l2 = l2_error / (l2_norm_true + 1e-10)  # Add epsilon to avoid division by zero
            metrics['relative_l2_monitor'] = relative_l2.item()

        return total_loss, metrics


# ==============================================================================
# PART 5: TRAINING LOOP
# ==============================================================================

class NEUFENETTrainer:
    """
    Training manager for NEUFENET.

    Handles:
    - Training loop with progress tracking
    - Validation
    - Learning rate scheduling
    - Model checkpointing
    - Logging and visualization
    """

    def __init__(self,
                 model: NEUFENET1D,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 loss_fn: NEUFENETLoss,
                 lr: float = 1e-3,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize trainer.

        Args:
            model: NEUFENET model
            train_loader: Training data loader
            val_loader: Validation data loader
            loss_fn: Loss function
            lr: Learning rate
            device: Device to train on
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn.to(device)
        self.device = device

        # Optimizer: Adam with weight decay for regularization
        self.optimizer = torch.optim.Adam(model.parameters(),
                                         lr=lr,
                                         weight_decay=1e-5)

        # Learning rate scheduler: reduce on plateau
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_relative_l2': [],
            'val_relative_l2': [],
            'train_energy_loss': [],
            'val_energy_loss': []
        }

    def train_epoch(self) -> dict:
        """Train for one epoch."""
        self.model.train()

        epoch_metrics = {
            'total_loss': 0.0,
            'energy_loss': 0.0
        }
        if self.loss_fn.use_supervised:
            epoch_metrics['relative_l2_monitor'] = 0.0

        for f, u_true in self.train_loader:
            f = f.to(self.device)
            u_true = u_true.to(self.device)

            # Forward pass
            u_pred = self.model(f)

            # Compute loss (data-free: only energy functional)
            loss, metrics = self.loss_fn(u_pred, f, u_true)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Accumulate metrics
            for key in metrics:
                if key in epoch_metrics:
                    epoch_metrics[key] += metrics[key]
                else:
                    epoch_metrics[key] = metrics[key]

        # Average over batches
        n_batches = len(self.train_loader)
        for key in epoch_metrics:
            epoch_metrics[key] /= n_batches

        return epoch_metrics

    def validate(self) -> dict:
        """Validate on validation set."""
        self.model.eval()

        epoch_metrics = {
            'total_loss': 0.0,
            'energy_loss': 0.0
        }
        if self.loss_fn.use_supervised:
            epoch_metrics['relative_l2_monitor'] = 0.0

        with torch.no_grad():
            for f, u_true in self.val_loader:
                f = f.to(self.device)
                u_true = u_true.to(self.device)

                # Forward pass
                u_pred = self.model(f)

                # Compute loss (data-free: only energy functional)
                loss, metrics = self.loss_fn(u_pred, f, u_true)

                # Accumulate metrics
                for key in metrics:
                    if key in epoch_metrics:
                        epoch_metrics[key] += metrics[key]
                    else:
                        epoch_metrics[key] = metrics[key]

        # Average over batches
        n_batches = len(self.val_loader)
        for key in epoch_metrics:
            epoch_metrics[key] /= n_batches

        return epoch_metrics

    def train(self, n_epochs: int, print_every: int = 10):
        """
        Train for multiple epochs.

        Args:
            n_epochs: Number of epochs to train
            print_every: Print progress every N epochs
        """
        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print("-" * 80)

        best_val_loss = float('inf')

        for epoch in range(1, n_epochs + 1):
            # Train
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Update learning rate
            self.scheduler.step(val_metrics['total_loss'])

            # Save history
            self.history['train_loss'].append(train_metrics['total_loss'])
            self.history['val_loss'].append(val_metrics['total_loss'])
            self.history['train_energy_loss'].append(train_metrics['energy_loss'])
            self.history['val_energy_loss'].append(val_metrics['energy_loss'])
            
            # Save monitoring metrics if available
            if 'relative_l2_monitor' in train_metrics:
                self.history['train_relative_l2'].append(train_metrics['relative_l2_monitor'])
                self.history['val_relative_l2'].append(val_metrics['relative_l2_monitor'])

            # Print progress
            if epoch % print_every == 0:
                msg = (f"Epoch {epoch:3d}/{n_epochs} | "
                       f"Train Loss: {train_metrics['total_loss']:.6f} | "
                       f"Val Loss: {val_metrics['total_loss']:.6f}")
                if 'relative_l2_monitor' in train_metrics:
                    msg += f" | Rel-L2: {val_metrics['relative_l2_monitor']:.4f}"
                msg += f" | LR: {self.optimizer.param_groups[0]['lr']:.2e}"
                print(msg)

            # Save best model
            if val_metrics['total_loss'] < best_val_loss:
                best_val_loss = val_metrics['total_loss']
                self.best_model_state = self.model.state_dict().copy()

        print("-" * 80)
        print(f"Training complete! Best val loss: {best_val_loss:.6f}")

        # Load best model
        self.model.load_state_dict(self.best_model_state)

    def plot_history(self):
        """Plot training history."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Total loss
        axes[0].plot(self.history['train_loss'], label='Train')
        axes[0].plot(self.history['val_loss'], label='Val')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Total Loss')
        axes[0].set_title('Total Loss')
        axes[0].legend()
        axes[0].grid(True)

        # Relative L2 error (monitoring only)
        if 'train_relative_l2' in self.history and len(self.history['train_relative_l2']) > 0:
            axes[1].plot(self.history['train_relative_l2'], label='Train')
            axes[1].plot(self.history['val_relative_l2'], label='Val')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Relative L2 Error')
            axes[1].set_title('Relative L2 Error (Monitoring)')
            axes[1].legend()
            axes[1].grid(True)
        else:
            axes[1].text(0.5, 0.5, 'No monitoring data', ha='center', va='center', transform=axes[1].transAxes)

        # Energy loss
        axes[2].plot(self.history['train_energy_loss'], label='Train')
        axes[2].plot(self.history['val_energy_loss'], label='Val')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Energy Loss')
        axes[2].set_title('Energy Loss (Galerkin Residual)')
        axes[2].legend()
        axes[2].grid(True)

        plt.tight_layout()
        return fig


# ==============================================================================
# PART 6: TESTING AND EVALUATION
# ==============================================================================

def test_convergence(model: NEUFENET1D,
                    resolutions: List[int] = [64, 128, 256],
                    k_test: Tuple[int, int] = (5, 15),
                    device: str = 'cpu'):
    """
    Test model convergence across different mesh resolutions.

    This tests a key property of NEUFENET: the solution should converge
    as we refine the mesh, similar to classical FEM.

    Args:
        model: Trained NEUFENET model
        resolutions: List of mesh resolutions to test
        k_test: Test parameters (k1, k2)
        device: Device to run on

    Returns:
        results: Dictionary with errors at each resolution
    """
    model.eval()
    k1, k2 = k_test

    results = {
        'resolutions': resolutions,
        'l2_errors': [],
        'h1_errors': [],
        'solutions': [],
        'true_solutions': [],
        'x_grids': []
    }

    print(f"\nTesting convergence for k1={k1}, k2={k2}")
    print("-" * 60)

    with torch.no_grad():
        for n_elem in resolutions:
            # Generate test data at this resolution
            test_dataset = PoissonDataset(n_elem, k_range=(k1, k2), n_samples=1)
            f = torch.FloatTensor(test_dataset.f_data).unsqueeze(1).to(device)
            u_true = test_dataset.u_data[0]
            x = test_dataset.x

            # Predict
            u_pred = model(f)
            u_pred_np = u_pred.cpu().numpy()[0, 0]

            # Compute errors
            l2_error = np.sqrt(np.mean((u_pred_np - u_true)**2))

            # H1 error: includes derivative
            h = 1.0 / n_elem
            du_pred = np.diff(u_pred_np) / h
            du_true = np.diff(u_true) / h
            h1_error = np.sqrt(np.mean((u_pred_np - u_true)**2) +
                              np.mean((du_pred - du_true)**2))

            results['l2_errors'].append(l2_error)
            results['h1_errors'].append(h1_error)
            results['solutions'].append(u_pred_np)
            results['true_solutions'].append(u_true)
            results['x_grids'].append(x)

            print(f"Resolution {n_elem:3d}: L2 error = {l2_error:.6e}, "
                  f"H1 error = {h1_error:.6e}")

    print("-" * 60)

    return results


def plot_convergence_results(results: dict):
    """Plot convergence test results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot solutions at different resolutions
    ax = axes[0, 0]
    for i, n_elem in enumerate(results['resolutions']):
        x = results['x_grids'][i]
        u_pred = results['solutions'][i]
        u_true = results['true_solutions'][i]

        if i == 0:
            ax.plot(x, u_true, 'k--', label='FEM Truth', linewidth=2)
        ax.plot(x, u_pred, label=f'NEUFENET (N={n_elem})', alpha=0.7)

    ax.set_xlabel('x')
    ax.set_ylabel('u(x)')
    ax.set_title('Solution Comparison')
    ax.legend()
    ax.grid(True)

    # Plot errors at finest resolution
    ax = axes[0, 1]
    x = results['x_grids'][-1]
    u_pred = results['solutions'][-1]
    u_true = results['true_solutions'][-1]
    error = np.abs(u_pred - u_true)

    ax.plot(x, error)
    ax.set_xlabel('x')
    ax.set_ylabel('|u_pred - u_true|')
    ax.set_title(f'Pointwise Error (N={results["resolutions"][-1]})')
    ax.grid(True)

    # Convergence plot: L2 error
    ax = axes[1, 0]
    h_values = [1.0/n for n in results['resolutions']]
    ax.loglog(h_values, results['l2_errors'], 'o-', label='L2 error')

    # Reference line: O(h^2) convergence
    ax.loglog(h_values, [h**2 * results['l2_errors'][0] / h_values[0]**2
                         for h in h_values],
             '--', label='O(h²) reference', alpha=0.5)

    ax.set_xlabel('h (element size)')
    ax.set_ylabel('L2 Error')
    ax.set_title('L2 Error Convergence')
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)

    # Convergence plot: H1 error
    ax = axes[1, 1]
    ax.loglog(h_values, results['h1_errors'], 'o-', label='H1 error')

    # Reference line: O(h) convergence for H1
    ax.loglog(h_values, [h * results['h1_errors'][0] / h_values[0]
                         for h in h_values],
             '--', label='O(h) reference', alpha=0.5)

    ax.set_xlabel('h (element size)')
    ax.set_ylabel('H1 Error')
    ax.set_title('H1 Error Convergence')
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    return fig


def visualize_predictions(model: NEUFENET1D,
                         dataset: PoissonDataset,
                         n_samples: int = 4,
                         device: str = 'cpu'):
    """
    Visualize model predictions on random samples.

    Args:
        model: Trained model
        dataset: Dataset to sample from
        n_samples: Number of samples to visualize
        device: Device to run on
    """
    model.eval()

    # Sample random indices
    indices = np.random.choice(len(dataset), size=n_samples, replace=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    x = dataset.x

    with torch.no_grad():
        for i, idx in enumerate(indices):
            f, u_true = dataset[idx]
            f = f.unsqueeze(0).to(device)
            u_true_np = u_true.numpy()[0]

            # Predict
            u_pred = model(f)
            u_pred_np = u_pred.cpu().numpy()[0, 0]

            # Get parameters for this sample
            k1 = dataset.k1_list[idx]
            k2 = dataset.k2_list[idx]

            # Plot
            ax = axes[i]
            ax.plot(x, u_true_np, 'k-', label='FEM Truth', linewidth=2)
            ax.plot(x, u_pred_np, 'r--', label='NEUFENET', linewidth=2)
            ax.set_xlabel('x')
            ax.set_ylabel('u(x)')
            ax.set_title(f'k1={k1}, k2={k2}')
            ax.legend()
            ax.grid(True)

            # Compute error
            l2_error = np.sqrt(np.mean((u_pred_np - u_true_np)**2))
            ax.text(0.5, 0.95, f'L2 error: {l2_error:.2e}',
                   transform=ax.transAxes, ha='center', va='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    return fig


# ==============================================================================
# PART 7: MAIN EXECUTION
# ==============================================================================

def main():
    """
    Main execution function demonstrating full NEUFENET workflow.
    """
    print("=" * 80)
    print("NEUFENET: Neural Finite Element Network for 1D Poisson Equation")
    print("=" * 80)

    # Configuration
    TRAIN_RESOLUTION = 128  # Mesh resolution for training
    BATCH_SIZE = 32
    N_EPOCHS = 1000  # Extended training
    LEARNING_RATE = 1e-3

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")

    # -------------------------------------------------------------------------
    # Step 1: Generate Training and Validation Data
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 1: Data Generation")
    print("=" * 80)

    # Training data: k1, k2 ∈ {1, ..., 20}
    train_dataset = PoissonDataset(
        n_elements=TRAIN_RESOLUTION,
        k_range=(1, 20),
        n_samples=None  # Generate all combinations: 20×20 = 400
    )

    # Validation data: subset of training distribution
    val_dataset = PoissonDataset(
        n_elements=TRAIN_RESOLUTION,
        k_range=(1, 20),
        n_samples=50  # Random subset
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Mesh resolution: {TRAIN_RESOLUTION} elements, {TRAIN_RESOLUTION+1} nodes")

    # -------------------------------------------------------------------------
    # Step 2: Initialize Model and Loss
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 2: Model Initialization")
    print("=" * 80)

    model = NEUFENET1D(
        n_nodes=TRAIN_RESOLUTION + 1,
        base_channels=16,  # Reduced from 32 (4× fewer params)
        depth=2  # Reduced from 3 (fewer downsampling levels)
    )

    loss_fn = NEUFENETLoss(
        n_elements=TRAIN_RESOLUTION,
        use_supervised=True  # Enable MSE monitoring (not used in loss, only for logging)
    )

    print(f"Model architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

    # -------------------------------------------------------------------------
    # Step 3: Train Model
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 3: Training")
    print("=" * 80)

    trainer = NEUFENETTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        lr=LEARNING_RATE,
        device=device
    )

    trainer.train(n_epochs=N_EPOCHS, print_every=10)

    # Plot training history
    fig = trainer.plot_history()
    plt.savefig('training_history.png', dpi=150)  # Save to current directory (workspace)
    print("\nTraining history saved to training_history.png")

    # -------------------------------------------------------------------------
    # Step 4: Test Convergence
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 4: Convergence Testing")
    print("=" * 80)

    convergence_results = test_convergence(
        model=model,
        resolutions=[64, 128, 256],
        k_test=(5, 15),
        device=device
    )

    fig = plot_convergence_results(convergence_results)
    plt.savefig('convergence.png', dpi=150)
    print("\nConvergence plots saved to convergence.png")

    # -------------------------------------------------------------------------
    # Step 5: Visualize Predictions
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 5: Prediction Visualization")
    print("=" * 80)

    fig = visualize_predictions(
        model=model,
        dataset=val_dataset,
        n_samples=4,
        device=device
    )
    plt.savefig('predictions.png', dpi=150)
    print("\nPrediction visualizations saved to predictions.png")

    # -------------------------------------------------------------------------
    # Step 6: Save Model
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 6: Save Model")
    print("=" * 80)

    torch.save({
        'model_state_dict': model.state_dict(),
        'resolution': TRAIN_RESOLUTION,
        'history': trainer.history
    }, '/home/tahmid/Development/FEMNET/NEUFENET/code/neufenet_model.pt')

    print("Model saved to neufenet_model.pt")

    print("\n" + "=" * 80)
    print("NEUFENET Training Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
