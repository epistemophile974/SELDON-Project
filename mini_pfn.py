import math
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

#VERIFICATION POUR masked_softmax
scores =torch.tensor([2.0, 1.0, 5.0])
print(masked_softmax(scores))

mask1 = torch.tensor([True, True, False])
print(masked_softmax(scores, mask1))

mask2 = torch.tensor([False, False, False])
print(masked_softmax(scores, mask2))

#--------------------------------------------------------------------------------------------------------------------------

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


#VERIFICATION POUR DotProductAttention
batch_size = 2
num_heads = 4
num_queries = 5
num_keys = 6
key_dim = 32
value_dim = 16
queries = torch.randn(batch_size, num_heads, num_queries, key_dim)
keys = torch.randn(batch_size, num_heads, num_keys, key_dim)
values = torch.randn(batch_size, num_heads, num_keys, value_dim)

allowed_keys_mask = torch.ones(batch_size, 1, num_queries, num_keys, dtype=torch.bool)
allowed_keys_mask[..., -1] = False  # interdit d'attendre la dernière clé

attention_layer = DotProductAttention(dropout=0.1)
attention_output = attention_layer(queries, keys, values, mask=allowed_keys_mask)

expected_output_shape = (batch_size, num_heads, num_queries, value_dim)
print(attention_output.shape == expected_output_shape)

last_key_weights = attention_layer.attention_weights[..., -1]
print(torch.allclose(last_key_weights, torch.zeros_like(last_key_weights)))

#--------------------------------------------------------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(self, num_hiddens, num_heads, dropout=0.0, bias = False, num_kv_heads = None):
        super().__init__()
        assert num_hiddens % num_heads == 0
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        assert num_heads % self.num_kv_heads == 0
        kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.attention = d2l.DotProductAttention(dropout)
        self.W_q = nn.Linear(num_hiddens, num_hiddens, bias=bias)
        self.W_k = nn.Linear(num_hiddens, kv_hiddens, bias=bias)
        self.W_v = nn.Linear(num_hiddens, kv_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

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
