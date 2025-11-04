import torch
import torch.nn as nn


class cnn_model(nn.Module):
  def __init__(self, in_dim, out_dim):
    # assume input figure 10 * 10
    super().__init__()
    self.model = nn.Sequential(
      nn.Conv2d(in_dim, 5, kernel_size=3),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size=2),
      nn.Flatten(),
      nn.Linear(80, out_dim)
    )
  
  def forward(self, x):
    return self.model(x)