"""Differentiable identity auxiliary loss (S1).

The bare denoising loss underweights the subject (S0 showed a generic face). This
adds gradient pressure for the identity path to reproduce the *specific* face:

    x0-latent  --TAESD-->  image  --center-crop-->  facenet  --cos--> reference

Everything here is differentiable and frozen:
  - TAESD (taesdxl): tiny VAE, decodes the 1-step x0 preview cheaply (spec's
    "Turbo's 1-step x0 is good enough"). Verified to take SDXL-scaled latents.
  - facenet (InceptionResnetV1/vggface2): torch ArcFace-style face embedder, so
    gradients flow (insightface's ONNX ArcFace can't backprop -- it stays the
    independent eval oracle in gen_id.py).

The crop is a fixed center crop (face is centered in our portraits), keeping the
whole path differentiable -- no detector in the graph.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderTiny
from facenet_pytorch import InceptionResnetV1
from . import config as C


class IdentityAux(nn.Module):
    def __init__(self, crop=0.7, is_sdxl=False):
        super().__init__()
        self.crop = crop
        # tiny VAE must match the model's latent space: taesd (SD1.x) vs taesdxl
        taesd_id = "madebyollin/taesdxl" if is_sdxl else "madebyollin/taesd"
        self.taesd = AutoencoderTiny.from_pretrained(
            taesd_id, torch_dtype=C.DTYPE).to(C.DEVICE)
        self.taesd.requires_grad_(False).eval()
        self.face = InceptionResnetV1(pretrained="vggface2").eval().to(C.DEVICE).float()
        self.face.requires_grad_(False)

    def embed(self, img_m11):
        """[B,3,H,W] in [-1,1] -> L2-normalized face embedding [B,512]."""
        b, _, h, w = img_m11.shape
        ch, cw = int(h * self.crop), int(w * self.crop)
        t, l = (h - ch) // 2, (w - cw) // 2
        face = img_m11[:, :, t:t + ch, l:l + cw]
        face = F.interpolate(face.float(), size=160, mode="bilinear", align_corners=False)
        return F.normalize(self.face(face), dim=-1)

    @torch.no_grad()
    def ref_embed(self, img_m11):
        return self.embed(img_m11)

    def loss(self, x0_latent, ref_emb):
        """Identity cosine loss on the decoded x0 preview. x0_latent: SDXL-scaled."""
        x0_latent = x0_latent.to(next(self.taesd.parameters()).dtype)
        img = self.taesd.decode(x0_latent).sample.clamp(-1, 1)
        e = self.embed(img)
        return (1 - (e * ref_emb).sum(-1)).mean()


def x0_from_eps(zt, eps, t, alphas_cumprod):
    """Recover the predicted clean latent x0 from an epsilon prediction."""
    a = alphas_cumprod[t].view(-1, 1, 1, 1)
    return (zt - (1 - a).sqrt() * eps) / a.sqrt()
