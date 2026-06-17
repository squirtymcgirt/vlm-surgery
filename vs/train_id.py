"""S2 — generalize across ~50 subjects with varied prompts.

Two changes from S1:
  - Many subjects (not one). The bridge must learn the *operation* "carry this
    reference's identity," not memorize one face. Pairs are sampled within a
    subject (ref != target, same person).
  - Varied text prompts per step. Identity must bind through the reference path
    while the text path varies -- this is what lets identity and editability
    coexist instead of trading off.

Frozen: Qwen, SDXL-Turbo UNet/VAE/text, TAESD, facenet. Trainable: projector +
decoupled to_k_ip/to_v_ip. Gate (eval_s2.py): gen(A) vs gen(B) discriminable.
"""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from diffusers import AutoPipelineForText2Image, DDPMScheduler
from . import config as C, decoupled as D
from .identity import QwenRef, Projector, pad_batch
from .idloss import IdentityAux, x0_from_eps

LFW = C.LFW_DIR


def pick_subjects(n_subjects, min_images, per_subject):
    """Even spread of subjects (by name) that have >= min_images images."""
    usable = [d for d in sorted(LFW.iterdir())
              if d.is_dir() and sum(1 for _ in d.glob("*.jpg")) >= min_images]
    idx = torch.linspace(0, len(usable) - 1, n_subjects).round().long().tolist()
    chosen = [usable[i] for i in dict.fromkeys(idx)]
    return {d.name: sorted(d.glob("*.jpg"))[:per_subject] for d in chosen}


def main(steps=None):
    size = C.IDENTITY["image_size"]
    bs = C.IDENTITY["batch"]
    steps = int(steps) if steps is not None else C.IDENTITY["steps"]
    lam, tmax = C.IDENTITY["id_lambda"], C.IDENTITY["aux_tmax"]
    prompts = C.IDENTITY["prompts"]
    # Train against a NON-distilled, full-range diffusion model (SD 1.5 base, or
    # SDXL base). Distilled UNets (Turbo) give ill-conditioned DDPM gradients.
    train_model = C.IDENTITY.get("train_model", "stable-diffusion-v1-5/stable-diffusion-v1-5")
    pipe = AutoPipelineForText2Image.from_pretrained(
        train_model, torch_dtype=C.DTYPE, safety_checker=None).to(C.DEVICE)
    pipe.set_progress_bar_config(disable=True)
    unet, vae = pipe.unet, pipe.vae
    is_sdxl = getattr(pipe, "text_encoder_2", None) is not None
    ctx_dim = unet.config.cross_attention_dim                    # 768 SD1.5 / 2048 SDXL
    print(f"train UNet: {train_model}  | sdxl={is_sdxl} ctx_dim={ctx_dim} res={size}")
    for m in (unet, vae, pipe.text_encoder):
        m.requires_grad_(False)
    if is_sdxl:
        pipe.text_encoder_2.requires_grad_(False)

    # precompute text embeds for every prompt template (model-agnostic)
    PE, POOL = [], []
    for p in prompts:
        if is_sdxl:
            pe, _, pooled, _ = pipe.encode_prompt(
                prompt=p, prompt_2=None, device=C.DEVICE, num_images_per_prompt=1,
                do_classifier_free_guidance=False)
            POOL.append(pooled[0])
        else:
            out = pipe.encode_prompt(p, C.DEVICE, 1, False)
            pe = out[0] if isinstance(out, (tuple, list)) else out
        PE.append(pe[0])
    PE = torch.stack(PE)
    POOL = torch.stack(POOL) if is_sdxl else None
    add_time = torch.tensor([[size, size, 0, 0, size, size]],
                            device=C.DEVICE, dtype=C.DTYPE) if is_sdxl else None

    # ---- precompute (frozen) over all subjects ----
    subjects = pick_subjects(C.IDENTITY["n_subjects"], C.IDENTITY["min_images"],
                             C.IDENTITY["per_subject"])
    n_imgs = sum(len(v) for v in subjects.values())
    print(f"S2: {len(subjects)} subjects, {n_imgs} images, steps={steps} bs={bs} "
          f"lambda_id={lam}  prompts={len(prompts)}")
    q = QwenRef()
    idaux = IdentityAux(is_sdxl=is_sdxl)
    vae32 = vae.to(torch.float32)
    tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(),
                    T.Normalize([0.5] * 3, [0.5] * 3)])
    hid, lat, remb, subj = [], [], [], []
    for si, (name, paths) in enumerate(subjects.items()):
        for p in paths:
            pil = Image.open(p).convert("RGB")
            hid.append(q.hidden(pil).cpu())
            x = tf(pil).unsqueeze(0).to(C.DEVICE)
            z = vae32.encode(x.float()).latent_dist.sample() * vae.config.scaling_factor
            lat.append(z.float().squeeze(0).cpu())
            remb.append(idaux.ref_embed(x.float()).squeeze(0).cpu())
            subj.append(si)
        if si % 10 == 0:
            print(f"  precompute subject {si+1}/{len(subjects)}")
    del q
    torch.cuda.empty_cache()
    lat = torch.stack(lat); remb = torch.stack(remb)
    subj = torch.tensor(subj)
    groups = [torch.where(subj == s)[0] for s in range(len(subjects))]
    groups = [g for g in groups if len(g) >= 2]                  # need pairs

    # ---- trainable set ----
    ip_layers = D.install_decoupled(unet, ip_dim=ctx_dim, scale=1.0,
                                    device=C.DEVICE, dtype=torch.float32)
    proj = Projector(ctx_dim=ctx_dim).to(C.DEVICE)
    unet.enable_gradient_checkpointing(); unet.train()
    sched = DDPMScheduler.from_config(pipe.scheduler.config)
    acp = sched.alphas_cumprod.to(C.DEVICE)
    opt = torch.optim.AdamW(list(proj.parameters()) + list(ip_layers.parameters()),
                            lr=C.IDENTITY["lr"])
    g = torch.Generator().manual_seed(0)

    def sample_pair():
        gi = torch.randint(0, len(groups), (1,), generator=g).item()
        idxs = groups[gi][torch.randperm(len(groups[gi]), generator=g)[:2]]
        return idxs[0].item(), idxs[1].item()

    for step in range(steps):
        ref, tgt, pidx = [], [], []
        for _ in range(bs):
            r, t = sample_pair(); ref.append(r); tgt.append(t)
            pidx.append(torch.randint(0, len(prompts), (1,), generator=g).item())
        ref, tgt = torch.tensor(ref), torch.tensor(tgt)
        pidx = torch.tensor(pidx)
        hb, mb = pad_batch([hid[i] for i in ref])
        ip = proj(hb.to(C.DEVICE), mb.to(C.DEVICE))
        z = lat[tgt].to(C.DEVICE, C.DTYPE)
        rb = remb[ref].to(C.DEVICE).float()
        noise = torch.randn_like(z)
        t = torch.randint(0, sched.config.num_train_timesteps, (bs,), device=C.DEVICE).long()
        zt = sched.add_noise(z, noise, t)
        D.set_ip_hidden(unet, ip)
        added = {"text_embeds": POOL[pidx].to(C.DEVICE),
                 "time_ids": add_time.repeat(bs, 1)} if is_sdxl else None
        with torch.autocast("cuda", dtype=C.DTYPE):
            pred = unet(zt, t, encoder_hidden_states=PE[pidx].to(C.DEVICE),
                        added_cond_kwargs=added).sample
        mse = F.mse_loss(pred.float(), noise.float())
        m = t < tmax
        aux = idaux.loss(x0_from_eps(zt[m], pred[m], t[m], acp), rb[m]) if m.any() \
            else torch.zeros((), device=C.DEVICE)
        loss = mse + lam * aux
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"step {step:4d}  loss {loss.item():.4f}  mse {mse.item():.4f}  "
                  f"id_cos {1 - aux.item():.3f}")

    C.OUT.mkdir(exist_ok=True)
    out = C.OUT / "identity_s2.pt"
    torch.save({"proj": proj.state_dict(), "ip": ip_layers.state_dict(),
                "n_tokens": C.IDENTITY["n_tokens"], "layer": C.IDENTITY["tap_layer"],
                "ctx_dim": ctx_dim, "is_sdxl": is_sdxl, "train_model": train_model,
                "subjects": list(subjects.keys())}, out)
    print(f"saved -> {out}  ({len(subjects)} subjects)")


if __name__ == "__main__":
    main(*sys.argv[1:])
