# -*- coding: utf-8 -*-
"""
TwoMatrix Neural Network Model for 2D FEM
Optimal architecture: Y = W1 @ X @ W2^T
"""

import torch
import torch.nn as nn


class DenseSpMV_TwoMatrix(nn.Module):
    """
    Two-matrix approach: Y = W1 @ X @ W2^T
    More expressive with two learnable matrices
    """
    def __init__(self, vector_dim=961, matrix_shape=(1, 961)):
        super().__init__()
        self.vector_dim = vector_dim
        self.m, self.n = matrix_shape
        assert self.m * self.n == vector_dim
        
        # Two transformation matrices
        self.W1 = nn.Parameter(torch.randn(self.m, self.m) * 0.02)
        self.W2 = nn.Parameter(torch.randn(self.n, self.n) * 0.02)
        
        self.bias = nn.Parameter(torch.zeros(vector_dim))
        
        # Calculate total parameters
        self.total_params = self.m * self.m + self.n * self.n + vector_dim
        
    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Reshape to matrix
        X_in = x.view(batch_size, self.m, self.n)
        
        # Two matrix multiplications: W1 @ X @ W2^T
        X_temp = torch.bmm(self.W1.unsqueeze(0).expand(batch_size, -1, -1), X_in)
        X_out = torch.bmm(X_temp, self.W2.t().unsqueeze(0).expand(batch_size, -1, -1))
        
        # Reshape back
        y = X_out.view(batch_size, self.vector_dim)
        y = y + self.bias
        
        return y.squeeze() if batch_size == 1 else y
