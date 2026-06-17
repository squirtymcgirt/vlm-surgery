"""IP-Adapter-style decoupled cross-attention for the SDXL UNet.

Each cross-attention layer (attn2) keeps its frozen text K/V and gains a parallel
*trainable* K/V for identity tokens. The two attentions are computed separately
against the same queries and summed, gated by a scale:

    out = Attn(q, k_text, v_text)  +  scale * Attn(q, k_id, v_id)

Decoupling (not concatenating identity onto the text sequence) is the point:
text and identity get their own K/V so identity can't be crowded out. `scale`
is a free inference-time dial over identity vs editability.

Only to_k_ip / to_v_ip are trainable here; everything else in the UNet is frozen.
Identity tokens are handed to the processors via `set_ip_hidden` before each
UNet forward (kept off the call signature so self-attn processors are untouched).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoupledCrossAttnProcessor(nn.Module):
    def __init__(self, inner_dim, ip_dim, scale=1.0):
        super().__init__()
        self.to_k_ip = nn.Linear(ip_dim, inner_dim, bias=False)
        self.to_v_ip = nn.Linear(ip_dim, inner_dim, bias=False)
        self.scale = scale
        self.ip_hidden = None          # set per-forward via set_ip_hidden()

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, **kwargs):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        # flatten 4D conv features to a token sequence if needed
        in4d = hidden_states.ndim == 4
        if in4d:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        b, seq, _ = hidden_states.shape

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        ctx = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
        if attn.norm_cross is not None:
            ctx = attn.norm_cross(ctx)

        q = attn.to_q(hidden_states)
        k = attn.to_k(ctx)
        v = attn.to_v(ctx)
        heads = attn.heads
        hd = q.shape[-1] // heads

        def split(x):
            return x.view(b, -1, heads, hd).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)

        # ---- decoupled identity path ----
        if self.ip_hidden is not None and self.scale != 0:
            ip = self.ip_hidden.to(hidden_states.dtype)
            ik = split(self.to_k_ip(ip))
            iv = split(self.to_v_ip(ip))
            ip_out = F.scaled_dot_product_attention(q, ik, iv)
            out = out + self.scale * ip_out

        out = out.transpose(1, 2).reshape(b, seq, heads * hd)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)            # dropout

        if in4d:
            out = out.transpose(1, 2).view(b, c, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


def install_decoupled(unet, ip_dim, scale=1.0, device="cuda", dtype=torch.float32):
    """Swap every cross-attn (attn2) processor for a decoupled one.

    Returns an nn.ModuleList of the trainable processors (to_k_ip/to_v_ip).
    """
    procs, trainable = {}, nn.ModuleList()
    for name, proc in unet.attn_processors.items():
        if name.endswith("attn2.processor"):           # cross-attention only
            attn = unet.get_submodule(name[: -len(".processor")])
            inner = attn.to_q.out_features
            p = DecoupledCrossAttnProcessor(inner, ip_dim, scale).to(device, dtype)
            procs[name] = p
            trainable.append(p)
        else:
            procs[name] = proc                          # keep self-attn default
    unet.set_attn_processor(procs)
    return trainable


def set_ip_hidden(unet, tokens):
    """Hand identity tokens [B, M, ip_dim] (or None) to every decoupled proc."""
    for p in unet.attn_processors.values():
        if isinstance(p, DecoupledCrossAttnProcessor):
            p.ip_hidden = tokens


def set_scale(unet, scale):
    for p in unet.attn_processors.values():
        if isinstance(p, DecoupledCrossAttnProcessor):
            p.scale = scale
