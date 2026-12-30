import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product(q, k, v, mask=None, retain_attention_grad=False):
    d_k = q.size(-1)
    attention_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # Supporte les masques booléens/0-1 (True/1 = autorisé, False/0 = masqué)
        mask_bool = mask.to(dtype=torch.bool, device=attention_logits.device)
        attention_logits = attention_logits.masked_fill(~mask_bool, -1e9)

    attention = F.softmax(attention_logits, dim=-1)

    if retain_attention_grad and attention.requires_grad:
        attention.retain_grad()

    output_values = torch.matmul(attention, v)
    return output_values, attention


class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, concat_heads_dim, num_heads):
        super().__init__()
        assert concat_heads_dim % num_heads == 0

        self.concat_heads_dim = concat_heads_dim
        self.num_heads = num_heads
        self.head_dim = concat_heads_dim // num_heads

        self.qkv_proj = nn.Linear(input_dim, 3 * concat_heads_dim)
        self.o_proj = nn.Linear(concat_heads_dim, concat_heads_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.qkv_proj.weight)
        nn.init.zeros_(self.qkv_proj.bias)
        nn.init.xavier_uniform_(self.o_proj.weight)
        nn.init.zeros_(self.o_proj.bias)

    def forward(self, x, mask=None, return_attention=False, retain_attention_grad=False):
        batch_size, seq_length, _ = x.size()
        qkv = self.qkv_proj(x)

        qkv = qkv.reshape(batch_size, seq_length, self.num_heads, 3 * self.head_dim)
        qkv = qkv.permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)

        values, attention = scaled_dot_product(
            q,
            k,
            v,
            mask=mask,
            retain_attention_grad=retain_attention_grad,
        )

        values = values.permute(0, 2, 1, 3).reshape(batch_size, seq_length, self.concat_heads_dim)
        o = self.o_proj(values)

        if return_attention:
            return o, attention
        return o


class EncoderBlock(nn.Module):
    def __init__(self, input_dim, num_heads, dim_feedforward, dropout=0.0):
        super().__init__()

        self.self_attention = MultiHeadAttention(input_dim, input_dim, num_heads)

        self.MLP = nn.Sequential(
            nn.Linear(input_dim, dim_feedforward),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
            nn.Linear(dim_feedforward, input_dim),
        )

        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, return_attention=False, retain_attention_grad=False):
        attention_out, attention = self.self_attention(
            x,
            mask=mask,
            return_attention=True,
            retain_attention_grad=retain_attention_grad,
        )

        
