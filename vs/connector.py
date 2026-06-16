"""The connector: the ONLY trained network. Maps VLM hidden states ->
SD conditioning via learned queries + cross-attention (Perceiver style).

Dims are passed in (auto-detected from the chosen models), so this adapts to
any VLM/SD pair. A checkpoint stores its own dims, so it reloads itself."""
import torch
import torch.nn as nn


class CrossBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, q, kv, key_padding_mask=None):
        a, _ = self.attn(
            self.ln_q(q), self.ln_kv(kv), self.ln_kv(kv),
            key_padding_mask=key_padding_mask,
        )
        q = q + a
        q = q + self.ff(self.ln_ff(q))
        return q


class Connector(nn.Module):
    """[B,S,vlm_hidden] (+mask) -> (seq[B,n_queries,sd_hidden], pool[B,pooled_dim]|None).

    `pooled_dim` is set only for diffusion models that also consume a pooled
    text vector (e.g. SDXL). It adds one extra learned "pool query" that
    cross-attends alongside the sequence queries and projects to `pooled_dim`.
    For single-encoder models (sd-turbo) `pooled_dim=None` and pool is None.
    """

    def __init__(self, vlm_hidden, n_queries, sd_hidden, depth=4, heads=8,
                 pooled_dim=None):
        super().__init__()
        # remember construction args so a checkpoint can rebuild itself
        self.dims = dict(vlm_hidden=vlm_hidden, n_queries=n_queries,
                         sd_hidden=sd_hidden, depth=depth, heads=heads,
                         pooled_dim=pooled_dim)
        d = vlm_hidden
        self.n_queries = n_queries
        self.pooled_dim = pooled_dim
        n_extra = 1 if pooled_dim else 0          # +1 query for the pooled vector
        self.queries = nn.Parameter(torch.randn(n_queries + n_extra, d) * 0.02)
        self.blocks = nn.ModuleList(CrossBlock(d, heads) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, sd_hidden))
        if pooled_dim:
            self.pool_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, pooled_dim))

    def forward(self, hidden, mask=None):
        b = hidden.shape[0]
        q = self.queries.unsqueeze(0).expand(b, -1, -1)
        kpm = (mask == 0) if mask is not None else None  # True = ignore
        for blk in self.blocks:
            q = blk(q, hidden, key_padding_mask=kpm)
        seq = self.out(q[:, :self.n_queries])
        pool = self.pool_out(q[:, self.n_queries]) if self.pooled_dim else None
        return seq, pool

    def save(self, path):
        torch.save({"dims": self.dims, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ckpt = torch.load(path, map_location=device)
        net = cls(**ckpt["dims"])
        net.load_state_dict(ckpt["state"])
        return net.to(device)
