import torch
import torch.nn as nn

class MLP(nn.Module):
  def __init__(self, in_dim, hid_dim, out_dim):
    super().__init__()
    self.model = nn.Sequential(
      nn.Linear(in_dim, hid_dim),
      nn.ReLU(),
      nn.Linear(hid_dim, out_dim)
    )
  
  def forward(self, x):
    return self.model(x)

  
class MLP_with_residual(nn.Module):
  def __init__(self, hid_dim):
    super().__init__()
    self.model = nn.Sequential(
      nn.Linear(hid_dim, hid_dim),
      nn.ReLU(),
      nn.Linear(hid_dim, hid_dim)
    )
  
  def forward(self, x):
    return x + self.model(x)