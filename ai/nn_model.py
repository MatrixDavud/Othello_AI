"""
nn_model.py
-----------
Neural network model for Reversi board evaluation.

Architecture:
  - Input: (2, 8, 8) — two channels for White and Black pieces
  - 2-3 convolutional layers with ReLU activation
  - Flattening and fully connected layers
  - Output: single scalar in [-1, 1] via Tanh activation

The output represents board quality from the AI's (White/'W') perspective:
  - Positive = good for White
  - Negative = good for Black
"""

import torch
import torch.nn as nn


class OthelloNet(nn.Module):
    """
    Convolutional Neural Network for evaluating Reversi board positions.

    Architecture:
      1. Conv2d(2 → 32 channels, 3x3 kernel) + ReLU + BatchNorm
      2. Conv2d(32 → 64 channels, 3x3 kernel) + ReLU + BatchNorm
      3. Conv2d(64 → 64 channels, 3x3 kernel) + ReLU + BatchNorm
      4. Fully connected layers
      5. Output layer with Tanh activation (range [-1, 1])
    """

    def __init__(self, use_batch_norm=True):
        """
        Initialize the OthelloNet model.

        Parameters
        ----------
        use_batch_norm : bool
            Whether to use batch normalization layers (default: True)
        """
        super(OthelloNet, self).__init__()

        self.use_batch_norm = use_batch_norm

        # ===== Convolutional Layers =====
        # Input: (batch, 2, 8, 8)
        self.conv1 = nn.Conv2d(2, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32) if use_batch_norm else None
        self.relu1 = nn.ReLU(inplace=True)

        # After conv1: (batch, 32, 8, 8)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64) if use_batch_norm else None
        self.relu2 = nn.ReLU(inplace=True)

        # After conv2: (batch, 64, 8, 8)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64) if use_batch_norm else None
        self.relu3 = nn.ReLU(inplace=True)

        # After conv3: (batch, 64, 8, 8)

        # ===== Fully Connected Layers =====
        # Flattened size: 64 * 8 * 8 = 4096
        self.fc1 = nn.Linear(64 * 8 * 8, 256)
        self.relu_fc1 = nn.ReLU(inplace=True)

        self.fc2 = nn.Linear(256, 64)
        self.relu_fc2 = nn.ReLU(inplace=True)

        # Output: single score
        self.fc_out = nn.Linear(64, 1)
        self.tanh_out = nn.Tanh()

    def forward(self, x):
        """
        Forward pass through the network.

        Parameters
        ----------
        x : torch.Tensor of shape (batch_size, 2, 8, 8)
            Batch of board states (2 channels: White and Black pieces)

        Returns
        -------
        torch.Tensor of shape (batch_size, 1)
            Evaluation scores in range [-1, 1]
        """
        # Convolutional block 1
        x = self.conv1(x)
        if self.bn1 is not None:
            x = self.bn1(x)
        x = self.relu1(x)

        # Convolutional block 2
        x = self.conv2(x)
        if self.bn2 is not None:
            x = self.bn2(x)
        x = self.relu2(x)

        # Convolutional block 3
        x = self.conv3(x)
        if self.bn3 is not None:
            x = self.bn3(x)
        x = self.relu3(x)

        # Flatten: (batch_size, 64, 8, 8) → (batch_size, 4096)
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = self.fc1(x)
        x = self.relu_fc1(x)

        x = self.fc2(x)
        x = self.relu_fc2(x)

        # Output layer with Tanh to constrain to [-1, 1]
        x = self.fc_out(x)
        x = self.tanh_out(x)

        return x


def create_model(use_batch_norm=True, device='cpu'):
    """
    Create and return an OthelloNet model on the specified device.

    Parameters
    ----------
    use_batch_norm : bool
        Whether to use batch normalization
    device : str
        PyTorch device ('cpu' or 'cuda')

    Returns
    -------
    OthelloNet model
    """
    model = OthelloNet(use_batch_norm=use_batch_norm)
    model.to(device)
    return model
