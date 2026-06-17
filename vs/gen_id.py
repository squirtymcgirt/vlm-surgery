"""Generate from a reference image, and run the S0 gate.

S0 gate (does identity flow through?):
  - pixel |on - off| >> 0       -> identity tokens actually affect the output.
  - ArcFace cos(on, ref) > cos(off, ref) -> they push it toward the subject.

`scale` is the decoupled dial: 0 = ablated (text only), 1 = full identity.
"""
import sys
import numpy as np
import torch
from PIL import Image
from diffusers import AutoPipelineForText2Image
from . import config as C, decoupled as D
from .identity import QwenRef, Projector, pad_batch
from .probe_face import get_app, detect
from .train_id import subject_images


def load(name, stage="s1"):
    path = C.OUT / f"identity_{stage}_{name}.pt"
    if not path.exists():
        path = C.OUT / f"identity_s0_{name}.pt"
    ck = torch.load(path, map_location=C.DEVICE)
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=C.DTYPE).to(C.DEVICE)
    pipe.set_progress_bar_config(disable=True)
    ip = D.install_decoupled(pipe.unet, ip_dim=2048, scale=1.0,
                             device=C.DEVICE, dtype=C.DTYPE)
    ip.load_state_dict(ck["ip"])
    proj = Projector(n_tokens=ck["n_tokens"]).to(C.DEVICE, C.DTYPE)
    proj.load_state_dict(ck["proj"])
    proj.eval()
    return pipe, proj, ck


def make_tokens(proj, qref, img):
    h = qref.hidden(img)
    hb, mb = pad_batch([h.cpu()])
    with torch.no_grad():
        return proj(hb.to(C.DEVICE, C.DTYPE), mb.to(C.DEVICE, C.DTYPE))


def gen(pipe, prompt, scale, tokens, seed=0, steps=4):
    D.set_ip_hidden(pipe.unet, tokens)
    D.set_scale(pipe.unet, scale)
    g = torch.Generator(C.DEVICE).manual_seed(seed)
    return pipe(prompt=prompt, num_inference_steps=steps,
                guidance_scale=0.0, generator=g).images[0]


def main(name="Colin_Powell", ref=None, scale=1.0, prompt=None):
    prompt = prompt or C.IDENTITY["prompt"]
    scale = float(scale)
    pipe, proj, ck = load(name)
    qref = QwenRef(layer=ck["layer"])
    ref = ref or str(subject_images(name)[0])
    refpil = Image.open(ref).convert("RGB")
    tok = make_tokens(proj, qref, refpil)

    on = gen(pipe, prompt, scale, tok)
    off = gen(pipe, prompt, 0.0, tok)
    C.OUT.mkdir(exist_ok=True)
    on.save(C.OUT / f"s0_{name}_on.png")
    off.save(C.OUT / f"s0_{name}_off.png")

    pixdiff = np.abs(np.array(on, float) - np.array(off, float)).mean()
    app = qref.app or get_app()
    remb, _ = detect(app, refpil)

    def cos(img):
        e, _ = detect(app, img)
        if e is None or remb is None:
            return float("nan")
        return float(np.dot(e, remb) / (np.linalg.norm(e) * np.linalg.norm(remb)))

    print(f"\n=== S0 gate (subject={name}, scale={scale}) ===")
    print(f"pixel |on-off|        = {pixdiff:6.2f}   (>>0 => identity wired through)")
    print(f"ArcFace cos(on,  ref) = {cos(on):6.3f}")
    print(f"ArcFace cos(off, ref) = {cos(off):6.3f}   (on should exceed off)")
    print(f"saved -> out/s0_{name}_on.png  /  out/s0_{name}_off.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
