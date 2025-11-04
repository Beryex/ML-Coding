import torch
import torch.nn as nn
import torch.nn.functional as F

class single_head_attention(nn.Module):
  def __init__(self, hid_dim):
    super().__init__()
    self.W_Q = nn.Linear(hid_dim, hid_dim)
    self.W_K = nn.Linear(hid_dim, hid_dim)
    self.W_V = nn.Linear(hid_dim, hid_dim)
  
  def forward(self, x):
    batch_size, seq_len, hid_dim = x.shape

    Q = self.W_Q(x)
    K = self.W_K(x)
    V = self.W_V(x)

    score = Q @ K.transpose(-1, -2) / (hid_dim ** 0.5)
    attn = F.softmax(score, dim=-1)
    output = attn @ V

    return output


class multi_head_attention(nn.Module):
  def __init__(self, hid_dim, head_num):
    super().__init__()
    self.W_Q = nn.Linear(hid_dim, hid_dim)
    self.W_K = nn.Linear(hid_dim, hid_dim)
    self.W_V = nn.Linear(hid_dim, hid_dim)
    self.W_O = nn.Linear(hid_dim, hid_dim)
    self.head_num = head_num
    self.head_dim = hid_dim // head_num
    assert self.head_num * self.head_dim == hid_dim
  
  def forward(self, x):
    batch_size, seq_len, hid_dim = x.shape

    Q = self.W_Q(x).reshape(batch_size, seq_len, self.head_num, self.head_dim).transpose(-2, -3).contiguous()
    K = self.W_K(x).reshape(batch_size, seq_len, self.head_num, self.head_dim).transpose(-2, -3).contiguous()
    V = self.W_V(x).reshape(batch_size, seq_len, self.head_num, self.head_dim).transpose(-2, -3).contiguous()

    score = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
    attn = F.softmax(score, dim=-1)
    out = attn @ V
    out = out.transpose(-2, -3).contiguous().reshape(batch_size, seq_len, hid_dim)
    out = self.W_O(out)

    return out


class single_head_attention_with_mask(nn.Module):
  def __init__(self, hid_dim):
    super().__init__()
    self.W_Q = nn.Linear(hid_dim, hid_dim)
    self.W_K = nn.Linear(hid_dim, hid_dim)
    self.W_V = nn.Linear(hid_dim, hid_dim)
  
  def forward(self, x, causal: bool = False, key_padding_mask: torch.Tensor = None, return_attn: bool = False):
    B, S, H = x.shape

    Q = self.W_Q(x)
    K = self.W_K(x)
    V = self.W_V(x)

    score = Q @ K.transpose(-1, -2) / (H ** 0.5)

    if causal:
      causal_mask = torch.triu(torch.ones(S, S, dtype=torch.bool, device=x.device), 1)
      score = score.masked_fill(causal_mask, torch.finfo(score.dtype).min)
    
    if key_padding_mask is not None:
      kpm = key_padding_mask.to(torch.bool).to(x.device)[:, None, :]
      score = score.masked_fill(kpm, torch.finfo(score.dtype).min)

    attn = F.softmax(score, dim=-1)
    output = attn @ V

    return (output, attn) if return_attn else output


class single_head_cross_attention(nn.Module):
  def __init__(self, H_dec, H_enc):
    super().__init__()
    self.W_Q = nn.Linear(H_dec, H_dec)
    self.W_K = nn.Linear(H_enc, H_dec)
    self.W_V = nn.Linear(H_enc, H_dec)
  
  def forward(self, x_dec, x_enc):
    B, S_dec, H_dec = x_dec.shape
    B, S_enc, H_enc = x_enc.shape

    Q = self.W_Q(x_dec)
    K = self.W_K(x_enc)
    V = self.W_V(x_enc)

    score = Q @ K.transpose(-1, -2) / (H_dec ** 0.5)
    attn = F.softmax(score, dim=-1)

    output = attn @ V

    return output


class multi_head_grouped_attention(nn.Module):
  def __init__(self, H, num_q_head, num_kv_head):
    super().__init__()
    self.Qh = num_q_head
    self.KVh = num_kv_head
    self.G = num_q_head // num_kv_head
    self.Dh = H // num_q_head
    assert self.Dh * num_q_head == H

    self.W_Q = nn.Linear(H, H)
    self.W_K = nn.Linear(H, self.KVh * self.Dh)
    self.W_V = nn.Linear(H, self.KVh * self.Dh)
    self.W_O = nn.Linear(H, H)
  
  def forward(self, x):
    B, S, H = x.shape

    Q = self.W_Q(x).reshape(B, S, self.Qh, self.Dh).transpose(-2, -3).contiguous()
    K = self.W_K(x).reshape(B, S, self.KVh, self.Dh).transpose(-2, -3).contiguous()
    V = self.W_V(x).reshape(B, S, self.KVh, self.Dh).transpose(-2, -3).contiguous()
    
    Q = Q.reshape(B, self.KVh, self.G, S, self.Dh)
    K = K.unsqueeze(2)
    V = V.unsqueeze(2)
    
    score = Q @ K.transpose(-1, -2) / (self.Dh ** 0.5)
    attn = F.softmax(score, dim=-1)

    output = attn @ V
    output = output.reshape(B, self.Qh, S, self.Dh).transpose(-2, -3).contiguous().reshape(B, S, H)
    output = self.W_O(output)

    return output
  

class single_head_attention_with_kvcache(nn.Module):
  def __init__(self, hid_dim):
    super().__init__()
    self.W_Q = nn.Linear(hid_dim, hid_dim)
    self.W_K = nn.Linear(hid_dim, hid_dim)
    self.W_V = nn.Linear(hid_dim, hid_dim)
  
  def forward(self, x, kv_cache: tuple[torch.Tensor] = None):
    batch_size, seq_len, hid_dim = x.shape

    Q = self.W_Q(x)
    K = self.W_K(x)
    V = self.W_V(x)

    if kv_cache is not None:
      prev_K, prev_V = kv_cache
      K = torch.concat([prev_K, K], dim=1)
      V = torch.concat([prev_V, V], dim=1)
    kv_cache = (K.detach(), V.detach())

    score = Q @ K.transpose(-1, -2) / (hid_dim ** 0.5)
    attn = F.softmax(score, dim=-1)
    output = attn @ V

    return output, kv_cache
  

import math
class RotaryEmbedding:
  def __init__(self, dim, base=1e4):
    assert dim % 2 == 0
    self.dim = dim
    self.base = base
    self.inv_freq = 1.0 / (base ** (torch.arange(0, dim//2) / (dim // 2)))

  def get_embed(self, seq_len, device, dtype=torch.float32):
    t = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1) # (S, 1)
    freqs = t * self.inv_freq.unsqueeze(0) # (S, H//2)
    cos, sin = freqs.cos(), freqs.sin()
    return cos, sin
  

def apply_rope_single_head(x, cos, sin):
  """x: (B,S,H), cos/sin: (S,H//2) """
  B, S, H = x.shape
  x_1 = x[:,:, :H//2]
  x_2 = x[:,:, H//2:]
  cos_e = cos.unsqueeze(0)
  sin_e = sin.unsqueeze(0)

  x_1_rot = x_1 * cos_e - x_2 * sin_e
  x_2_rot = x_1 * sin_e + x_2 * cos_e

  return torch.cat([x_1_rot, x_2_rot], dim=-1)

class single_head_attention_with_rope(nn.Module):
  def __init__(self, hid_dim):
    super().__init__()
    self.W_Q = nn.Linear(hid_dim, hid_dim)
    self.W_K = nn.Linear(hid_dim, hid_dim)
    self.W_V = nn.Linear(hid_dim, hid_dim)
    self.rope = RotaryEmbedding(hid_dim)
  
  def forward(self, x):
    B, S, H = x.shape

    Q = self.W_Q(x)
    K = self.W_K(x)
    V = self.W_V(x)

    cos, sin = self.rope.get_embed(S, x.device)

    Q = apply_rope_single_head(Q, cos, sin)
    K = apply_rope_single_head(K, cos, sin)

    score = Q @ K.transpose(-1, -2) / (H ** 0.5)
    attn = F.softmax(score, dim=-1)
    output = attn @ V

    return output
