"""S2 gate: are generated identities discriminable?

Loads the adapter and infers on the SAME model it was trained on (SD 1.5 / SDXL
base), with proper classifier-free guidance: identity tokens go on the
CONDITIONAL pass only ([zeros, tok]) so they don't cancel in the CFG subtraction.

For K subjects, encode a (held-out) reference, generate, embed with the
independent ArcFace oracle, and build cos(gen_i, ref_j). Diagonal high +
off-diagonal low + high rank-1 => different references make different people.
"""
import sys
import numpy as np
import torch
from PIL import Image
from diffusers import AutoPipelineForText2Image
from . import config as C, decoupled as D
from .identity import QwenRef, Projector, pad_batch
from .probe_face import detect
from .train_id import LFW


def load():
    ck = torch.load(C.OUT / "identity_s2.pt", map_location=C.DEVICE)
    pipe = AutoPipelineForText2Image.from_pretrained(
        ck["train_model"], torch_dtype=C.DTYPE, safety_checker=None).to(C.DEVICE)
    pipe.set_progress_bar_config(disable=True)
    ip = D.install_decoupled(pipe.unet, ip_dim=ck["ctx_dim"], scale=1.0,
                             device=C.DEVICE, dtype=C.DTYPE)
    ip.load_state_dict(ck["ip"])
    proj = Projector(n_tokens=ck["n_tokens"], ctx_dim=ck["ctx_dim"]).to(C.DEVICE, C.DTYPE)
    proj.load_state_dict(ck["proj"]); proj.eval()
    return pipe, proj, ck


def generate(pipe, proj, qref, refpil, prompt, scale, seed=0):
    h = qref.hidden(refpil)
    hb, mb = pad_batch([h.cpu()])
    tok = proj(hb.to(C.DEVICE, C.DTYPE), mb.to(C.DEVICE, C.DTYPE))
    guidance = C.IDENTITY.get("infer_guidance", 7.5)
    ipt = torch.cat([torch.zeros_like(tok), tok]) if guidance > 1 else tok  # cond-only
    D.set_ip_hidden(pipe.unet, ipt); D.set_scale(pipe.unet, scale)
    g = torch.Generator(C.DEVICE).manual_seed(seed)
    return pipe(prompt=prompt, num_inference_steps=C.IDENTITY.get("infer_steps", 30),
                guidance_scale=guidance, height=C.IDENTITY["image_size"],
                width=C.IDENTITY["image_size"], generator=g).images[0]


def main(k=10, scale=1.0):
    k, scale = int(k), float(scale)
    pipe, proj, ck = load()
    qref = QwenRef(layer=ck["layer"])
    prompt = C.IDENTITY["prompt"]
    held = C.IDENTITY["per_subject"]

    gens, refs, names = [], [], []
    for i, name in enumerate(ck["subjects"][:k]):
        paths = sorted((LFW / name).glob("*.jpg"))
        rpil = Image.open(paths[min(held, len(paths) - 1)]).convert("RGB")
        re, _ = detect(qref.app, rpil)
        if re is None:
            continue
        img = generate(pipe, proj, qref, rpil, prompt, scale, seed=i)  # per-subject seed
        img.save(C.OUT / f"s2_gen_{name}.png")
        ge, _ = detect(qref.app, img)
        if ge is None:
            print(f"  {name}: no face detected in generation"); continue
        gens.append(ge / np.linalg.norm(ge)); refs.append(re / np.linalg.norm(re))
        names.append(name)

    G, R = np.stack(gens), np.stack(refs)
    M = G @ R.T
    diag, off = np.diag(M), M[~np.eye(len(M), dtype=bool)]
    print(f"\n=== S2 discriminability ({len(names)} subjects, scale {scale}) ===")
    print(f"same-subject  cos(gen, own ref):   mean {diag.mean():.3f}  min {diag.min():.3f}")
    print(f"cross-subject cos(gen, other ref): mean {off.mean():.3f}  max {off.max():.3f}")
    print(f"gap (same - cross) = {diag.mean() - off.mean():.3f}   (>0 => discriminable)")
    print(f"gen->ref rank-1 identification:    {(M.argmax(1) == np.arange(len(M))).mean():.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
