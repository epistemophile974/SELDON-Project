import torch
import torch.nn as nn
import torch.nn.functional as F

def masked_softmax(scores: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return F.softmax(scores, dim=-1)

    mask = mask.to(device=scores.device, dtype=torch.bool).expand_as(scores)
    has_valid = mask.any(dim=-1, keepdim=True)  # True si au moins une clé est autorisée

    # On met -inf uniquement là où c'est masqué, mais on garde 0.0 en secours pour éviter NaN
    neg_inf = torch.finfo(scores.dtype).min
    safe_scores = torch.where(mask, scores, torch.full_like(scores, neg_inf))

    # Si une ligne est entièrement masquée, on remplace ses scores par 0 avant softmax
    # (la sortie sera ensuite mise à 0 par has_valid)
    softmax_input = torch.where(has_valid, safe_scores, torch.zeros_like(scores))
    probs = F.softmax(softmax_input, dim=-1)

    # Zéro partout où la ligne était entièrement masquée
    return torch.where(has_valid, probs, torch.zeros_like(probs))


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
