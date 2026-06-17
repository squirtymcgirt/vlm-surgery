"""Reference -> identity tokens.

QwenRef:  crop the face, run frozen Qwen, return the image-token hidden states at
          an early layer (where the probe found identity lives).
Projector: a small Perceiver resampler (reused Connector) mapping those hidden
          states down to a few identity tokens at the SDXL cross-attn dim (2048).
          This small token count is the anti-copy-collapse bottleneck.
"""
import numpy as np
import torch
from PIL import Image
from . import config as C
from .connector import Connector
from .probe_face import get_app, detect


class QwenRef:
    """Frozen Qwen3-VL as an identity feature extractor over face crops."""

    def __init__(self, layer=None, crop=True):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.layer = layer if layer is not None else C.IDENTITY["tap_layer"]
        self.proc = AutoProcessor.from_pretrained(C.VLM_PATH)
        self.model = AutoModelForImageTextToText.from_pretrained(
            C.VLM_PATH, torch_dtype=C.DTYPE, device_map=C.DEVICE).eval()
        self.model.requires_grad_(False)
        self.img_tok = self.model.config.image_token_id
        self.app = get_app() if crop else None

    def crop(self, img):
        if self.app is None:
            return img
        _, c = detect(self.app, img)
        return c if c is not None else img

    @torch.no_grad()
    def hidden(self, img, do_crop=True):
        """PIL/path -> [n_img_tokens, 2048] image-token hidden states (cropped)."""
        if not isinstance(img, Image.Image):
            img = Image.open(img).convert("RGB")
        if do_crop:
            img = self.crop(img)
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": "Describe this person's face."}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to(C.DEVICE)
        out = self.model(**inp, output_hidden_states=True)
        mask = (inp.input_ids[0] == self.img_tok)
        return out.hidden_states[self.layer][0][mask].float()      # [n_img, 2048]


class Projector(torch.nn.Module):
    """[n_img, 2048] (+mask) -> [n_tokens, ctx_dim] identity tokens.

    ctx_dim is the diffusion model's cross-attention context dim:
    768 for SD 1.5, 2048 for SDXL.
    """

    def __init__(self, n_tokens=None, ctx_dim=2048, depth=2, heads=8):
        super().__init__()
        n_tokens = n_tokens or C.IDENTITY["n_tokens"]
        # reuse the Perceiver resampler: vlm_hidden 2048 -> ctx_dim, no pooled head
        self.net = Connector(vlm_hidden=2048, n_queries=n_tokens, sd_hidden=ctx_dim,
                             depth=depth, heads=heads, pooled_dim=None)

    def forward(self, hidden, mask=None):
        seq, _ = self.net(hidden, mask)
        return seq                                                 # [B, n_tokens, 2048]


def pad_batch(hiddens):
    """List of [n_i, 2048] -> (padded [B, S, 2048], mask [B, S])."""
    S = max(h.shape[0] for h in hiddens)
    B = len(hiddens)
    out = torch.zeros(B, S, 2048)
    mask = torch.zeros(B, S)
    for i, h in enumerate(hiddens):
        out[i, :h.shape[0]] = h
        mask[i, :h.shape[0]] = 1
    return out, mask
