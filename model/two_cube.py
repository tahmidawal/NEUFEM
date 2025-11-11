# -*- coding: utf-8 -*-
"""
TwoMatrix Neural Network Model for 2D FEM
Optimal architecture: Y = W1 @ X @ W2^T
"""

import torch
import torch.nn as nn


class DenseSpMV_TwoCube(nn.Module):
    """
    Two-matrix approach: Y = W1 @ X @ W2^T
    More expressive with two learnable matrices
    """
    def __init__(self, vector_dim=961, matrix_shape=(1, 961), rank=2):
        super().__init__()
        self.vector_dim = vector_dim
        self.m, self.n = matrix_shape
        self.rank = rank
        assert self.m * self.n == vector_dim
        
        # Rank-R set of transformation matrices (a "cube" of channels)
        # W1: (R, m, m), W2: (R, n, n), coeff: (R,)
        self.W1 = nn.Parameter(torch.randn(self.rank, self.m, self.m) * 0.02)
        self.W2 = nn.Parameter(torch.randn(self.rank, self.n, self.n) * 0.02)
        self.coeff = nn.Parameter(torch.ones(self.rank))
        
        self.bias = nn.Parameter(torch.zeros(vector_dim))
        
        # Calculate total parameters
        self.total_params = (
            self.rank * self.m * self.m +
            self.rank * self.n * self.n +
            self.rank +
            vector_dim
        )
        
    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Reshape to matrix
        X_in = x.view(batch_size, self.m, self.n)
        
        # Compute rank-R bilinear transforms and combine:
        # For each r: X_r = W1[r] @ X @ W2[r]^T, then sum_r coeff[r] * X_r
        # Expand per-batch and per-rank
        X_rep = X_in.unsqueeze(1).expand(-1, self.rank, -1, -1).contiguous()  # (B, R, m, n)
        W1_rep = self.W1.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous()  # (B, R, m, m)
        W2_T = self.W2.transpose(1, 2)  # (R, n, n), transpose for right-multiply
        W2_rep = W2_T.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous()  # (B, R, n, n)

        # Flatten (B, R) into batch for bmm
        BR = batch_size * self.rank
        X_flat = X_rep.view(BR, self.m, self.n)  # (BR, m, n)
        W1_flat = W1_rep.view(BR, self.m, self.m)  # (BR, m, m)
        W2_flat = W2_rep.view(BR, self.n, self.n)  # (BR, n, n)

        X_tmp = torch.bmm(W1_flat, X_flat)        # (BR, m, n)
        X_out_all = torch.bmm(X_tmp, W2_flat)     # (BR, m, n)
        X_out_all = X_out_all.view(batch_size, self.rank, self.m, self.n)  # (B, R, m, n)

        # Weighted sum over rank dimension
        y_mat = (X_out_all * self.coeff.view(1, self.rank, 1, 1)).sum(dim=1)  # (B, m, n)
        
        # Reshape back
        y = y_mat.view(batch_size, self.vector_dim)
        y = y + self.bias
        
        return y.squeeze() if batch_size == 1 else y
