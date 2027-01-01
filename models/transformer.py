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

        x = x + self.dropout(attention_out)
        x = self.norm1(x)

        mlp_out = self.MLP(x)
        x = x + self.dropout(mlp_out)
        x = self.norm2(x)
        
        if return_attention:
            return x, attention
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, num_layers, **block_args):
        super().__init__()
        self.layers = nn.ModuleList([EncoderBlock(**block_args) for _ in range(num_layers)])

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x

    def get_attention_maps(self, x, mask=None, return_outputs=False):
        attn_maps = []
        for layer in self.layers:
            x, attn_map = layer(x, mask, return_attention=True)
            attn_maps.append(attn_map)
        if return_outputs:
            return x, attn_maps
        return attn_maps

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pos_enc = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pos_enc[:, 0::2] = torch.sin(position * div_term)
        pos_enc[:, 1::2] = torch.cos(position * div_term)
        pos_enc = pos_enc.unsqueeze(0)

        self.register_buffer("pos_enc", pos_enc, persistent=False)

    def forward(self, x):
        return x + self.pos_enc[:, : x.size(1)]


class TransformerPredictor(nn.Module):
    def __init__(
        self,
        input_dim,
        model_dim,
        num_classes,
        num_heads,
        num_layers,
        dropout=0.0,
        input_dropout=0.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.model_dim = model_dim
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.input_dropout = input_dropout

        self.input_net = nn.Sequential(
            nn.Dropout(self.input_dropout),
            nn.Linear(self.input_dim, self.model_dim),
        )
        self.positional_encoding = PositionalEncoding(d_model=self.model_dim)
        self.transformer = TransformerEncoder(
            num_layers=self.num_layers,
            input_dim=self.model_dim,
            dim_feedforward=2 * self.model_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
        )
        self.output_net = nn.Sequential(
            nn.Linear(self.model_dim, self.model_dim),
            nn.LayerNorm(self.model_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.model_dim, self.num_classes),
        )

    def forward(self, x, mask=None, add_positional_encoding=True):
        x = self.input_net(x)
        if add_positional_encoding:
            x = self.positional_encoding(x)
        x = self.transformer(x, mask=mask)
        return self.output_net(x)

    def get_attention_maps(self, x, mask=None, add_positional_encoding=True, return_outputs=False):
        x = self.input_net(x)
        if add_positional_encoding:
            x = self.positional_encoding(x)
        transf_outputs, attn_maps = self.transformer.get_attention_maps(x, mask, return_outputs=True)
        if return_outputs:
            return self.output_net(transf_outputs), attn_maps
        return attn_maps
