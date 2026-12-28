import torch
import torch.nn as nn
import torch.nn.functional as F

def masked_softmax(scores, mask= None):
    """
    Applique un softmax sur la dernière dimension en masquant les positions interdites.
    mask: booléen broadcastable vers scores.shape, True = position autorisée.
    """
    if mask is not None:
        mask = mask.to(device=scores.device, dtype=torch.bool)
        mask = mask.expand_as(scores)
        neg_inf = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, neg_inf)

    probs = F.softmax(scores, dim=-1)

    # Si une ligne entière est masquée
    if mask is not None:
        probs = probs * mask.to(probs.dtype)
        denom = probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probs = probs / denom

    return probs

class DotProductAttention(nn.Module):
  def __init__(self, dropout=0.0):
    super().__init__()
    self.dropout = nn.Dropout(dropout)
    self.attention_weights = None

  # Shape of queries: (..., no. of queries, d)
  # Shape of keys: (..., no. of key-value pairs, d)
  # Shape of values: (..., no. of key-value pairs, value dimension)
  # mask: boolean, broadcastable to (..., no. of queries, no. of keys), True where a query may attend to a key
  
  def forward(self, queries, keys, values, mask=None):
        d = queries.shape[-1]
        scores = (queries @ keys.transpose(-2, -1)) / math.sqrt(d)
        self.attention_weights = masked_softmax(scores, mask)
        return self.dropout(self.attention_weights) @ values
  
scores = torch.tensor([[2.0, 1.0, 5.0]])

# 1. mask = None -> softmax normal
print(F.softmax(scores, dim=-1))
# ~ tensor([[0.0471, 0.0173, 0.9356]])

# 2. mask -> interdit la 3e position (celle qui avait 5.0)
mask = torch.tensor([[True, True, False]])
masked_scores = scores.masked_fill(~mask, float("-inf"))
print(F.softmax(masked_scores, dim=-1))
# ~ tensor([[0.7311, 0.2689, 0.0000]])



torch.manual_seed(0)
sigma = 0.5 # écart-type du bruit

def batch(B, n):
    a = torch.randn(B, 1)
    x = 4*torch.rand(B, n+1) - 2
    y = a*x + S*torch.randn(B, n+1)
    cible = y[:, -1].clone()
    flag = torch.zeros(B, n+1); flag[:, -1] = 1
    y[:, -1] = 0 
    return torch.stack([x, y, flag], -1), cible
