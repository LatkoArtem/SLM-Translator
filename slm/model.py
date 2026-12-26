"""The Transformer from the notebook, cells In [2] to In [8], and init_weights from In [26].

The code is copied without changes, so the published weights load into it. That includes a mistake in the
positional encoding: sine and cosine alternate over positions (rows of pe), not over dimensions (columns).
"""
import torch
import torch.nn as nn

# Sizes from cell In [23]. max_len is PADDED_LEN, as the notebook passes it.
BASE = dict(d_model=512, num_heads=8, dim_ff=2048, num_layers=6, max_len=128, dropout=0.1)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q = nn.Parameter(torch.randn(num_heads, d_model, self.d_head))
        self.k = nn.Parameter(torch.randn(num_heads, d_model, self.d_head))
        self.v = nn.Parameter(torch.randn(num_heads, d_model, self.d_head))

        self.dropout = nn.Dropout(dropout)

    def forward(self, X, kv_input=None, mask=None, apply_causal_masking=True):
        B, T, d = X.shape
        H = self.num_heads
        d_h = self.d_head

        kv_source = kv_input if kv_input is not None else X

        Q = torch.einsum('btd,hdf->bhtf', X, self.q)
        K = torch.einsum('btd,hdf->bhtf', kv_source, self.k)
        V = torch.einsum('btd,hdf->bhtf', kv_source, self.v)

        scores = torch.einsum("bhtf,bhsf->bhts", Q, K) / (d_h ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))

        if apply_causal_masking:
            causal_mask = torch.triu(torch.ones(T, T, device=X.device), diagonal=1).bool()
            scores = scores.masked_fill(causal_mask, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.einsum("bhts,bhsf->bhtf", attn, V)

        out = out.permute(0, 2, 1, 3).reshape(B, T, d)

        return out


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, X):
        rms_norm = torch.sqrt(torch.sum((X ** 2), dim=-1, keepdim=True) / self.d_model + self.eps)
        y = self.gamma * X / rms_norm

        return y


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_ff, dropout=0.1, eps=1e-6):
        super().__init__()
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm1 = RMSNorm(d_model, eps)
        self.norm2 = RMSNorm(d_model, eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, X, mask=None):
        X = X + self.dropout1(self.mhsa(self.norm1(X), apply_causal_masking=False, mask=mask))
        X = X + self.dropout2(self.ff(self.norm2(X)))

        return X


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_ff, dropout=0.1, eps=1e-6):
        super().__init__()
        self.masked_mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.cross_mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)

        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout)
        )

        self.norm1 = RMSNorm(d_model, eps)
        self.norm2 = RMSNorm(d_model, eps)
        self.norm3 = RMSNorm(d_model, eps)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, X, enc_output, src_mask=None, tgt_mask=None):
        X = X + self.dropout1(self.masked_mhsa(self.norm1(X), apply_causal_masking=True, mask=tgt_mask))
        X = X + self.dropout2(self.cross_mhsa(self.norm2(X), kv_input=enc_output, apply_causal_masking=False, mask=src_mask))
        X = X + self.dropout3(self.ff(self.norm3(X)))

        return X


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, dim_ff, num_layers=6, max_len=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.max_len = max_len

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_indices = torch.arange(0, d_model).float().unsqueeze(0)
        div = 10000 ** (div_indices / d_model)
        pe[0::2] = torch.sin(position / div)[::2]
        pe[1::2] = torch.cos(position / div)[1::2]
        self.register_buffer('positional_encoding', pe.unsqueeze(0))
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, dim_ff)
            for _ in range(num_layers)
        ])

        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, mask=None):
        seq_len = X.size(1)
        X = self.embedding(X) + self.positional_encoding[:, :seq_len, :]
        X = self.dropout(X)

        for layer in self.layers:
            X = layer(X, mask=mask)

        return self.norm(X)


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, dim_ff, num_layers=6, max_len=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, d_model)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_indices = torch.arange(0, d_model).float().unsqueeze(0)
        div = 10000 ** (div_indices / d_model)
        pe[0::2] = torch.sin(position / div)[::2]
        pe[1::2] = torch.cos(position / div)[1::2]
        self.register_buffer('positional_encoding', pe.unsqueeze(0))
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, dim_ff)
            for _ in range(num_layers)
        ])

        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, enc_output, src_mask=None, tgt_mask=None):
        seq_len = X.size(1)
        X = self.embedding(X) + self.positional_encoding[:, :seq_len, :]
        X = self.dropout(X)

        for layer in self.layers:
            X = layer(X, enc_output, src_mask=src_mask, tgt_mask=tgt_mask)

        return self.norm(X)


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, dim_ff, num_layers=6, max_len=512, dropout=0.1):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, d_model, num_heads, dim_ff, num_layers, max_len, dropout)
        self.decoder = TransformerDecoder(vocab_size, d_model, num_heads, dim_ff, num_layers, max_len, dropout)
        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, input_seq, target_seq, pad_token_idx):
        input_mask = (input_seq == pad_token_idx)[:, None, None, :]
        target_mask = (target_seq == pad_token_idx)[:, None, None, :]
        enc_output = self.encoder(input_seq, input_mask)
        dec_output = self.decoder(target_seq, enc_output, src_mask=input_mask, tgt_mask=target_mask)
        logits = self.output_layer(dec_output)

        return logits


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0, std=0.02)
    elif isinstance(m, MultiHeadSelfAttention):
        nn.init.xavier_uniform_(m.q)
        nn.init.xavier_uniform_(m.k)
        nn.init.xavier_uniform_(m.v)
