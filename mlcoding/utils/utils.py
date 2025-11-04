import torch
import torch.nn as nn
import torch.nn.functional as F


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
  V = logits.shape[-1]
  k = max(1, min(k, V))

  thresh = torch.topk(logits, k, dim=-1).values[..., -1, None]
  return logits.masked_fill(logits < thresh, float("-inf"))


def sample_top_k(
  logits: torch.Tensor,
  k: int = 50,
  temperature: float = 1.0,
) -> torch.Tensor:
  assert temperature > 0

  if k == 1:
    return torch.argmax(logits, dim=-1)
  
  filtered = top_k_filter(logits, k)
  probs = F.softmax(filtered / temperature, dim=-1)
  return torch.multinomial(probs, num_samples=1).squeeze(-1)


def patchify(x: torch.Tensor, patch_size: int):
  B, C, H, W = x.shape
  assert H % patch_size == 0 and W % patch_size == 0

  patches = F.unfold(x, kernel_size=patch_size, stride=patch_size)  # (B, C*P*P, N), N = H/P * W/P
  patches = patches.transpose(-1, -2) # (B, N, C*P*P)

  return patches.contiguous()


def unpatchify(patches: torch.Tensor, patch_size: int, img_hw: tuple[int, int], channels: int):
  B, N, CPP = patches.shape
  P = patch_size
  H, W = img_hw
  C = channels
  assert CPP == C * P * P
  assert N == W // P * H // P

  patches = patches.transpose(-1, -2)
  x = F.fold(patches, output_size=(H, W), kernel_size=P, stride=P)

  return x
