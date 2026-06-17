"""S1 — make identity actually transfer: reference != target pose pairs + an
identity auxiliary loss on the decoded x0 preview.

Per step: a reference image gives Qwen identity tokens; a *different* image of the
same subject is the denoising target. The bare denoising loss is combined with a
facenet identity cosine on the decoded x0 (see vs/idloss.py), which supplies the
gradient pressure S0 lacked. Reference != target is itself the anti-copy signal
(the pixels aren't transferable, only identity is).

Frozen: Qwen, SDXL-Turbo UNet/VAE/text, TAESD, facenet. Trainable: projector +
decoupled to_k_ip/to_v_ip.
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

LFW = Path("/media/dad/Train/Datasets/Labeled-Faces-in-the-Wild/"
           "lfw-deepfunneled/lfw-deepfunneled")


def subject_images(name, k=40):
    return sorted((LFW / name).glob("*.jpg"))[:k]


def main(name="Colin_Powell", steps=None):
    size = C.IDENTITY["image_size"]
    bs = C.IDENTITY["batch"]
    steps = int(steps) if steps is not None else C.IDENTITY["steps"]
    lam = C.IDENTITY["id_lambda"]
    tmax = C.IDENTITY["aux_tmax"]
    print(f"S1 subject={name} steps={steps} bs={bs} lambda_id={lam} aux_tmax={tmax}")

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=C.DTYPE).to(C.DEVICE)
    pipe.set_progress_bar_config(disable=True)
    unet, vae = pipe.unet, pipe.vae
    for m in (unet, vae, pipe.text_encoder, pipe.text_encoder_2):
        m.requires_grad_(False)

    pe, _, pooled, _ = pipe.encode_prompt(
        prompt=C.IDENTITY["prompt"], prompt_2=None, device=C.DEVICE,
        num_images_per_prompt=1, do_classifier_free_guidance=False)
    add_time = torch.tensor([[size, size, 0, 0, size, size]],
                            device=C.DEVICE, dtype=C.DTYPE)

    # ---- precompute (frozen): qwen tokens, target latents, facenet ref embeds ----
    imgs = subject_images(name)
    print(f"{len(imgs)} images; precomputing qwen + latents + facenet ref embeds...")
    q = QwenRef()
    idaux = IdentityAux()
    vae32 = vae.to(torch.float32)                              # fp16 SDXL VAE encode NaNs
    tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(),
                    T.Normalize([0.5] * 3, [0.5] * 3)])         # -> [-1,1]
    hid, lat, remb = [], [], []
    for p in imgs:
        pil = Image.open(p).convert("RGB")
        hid.append(q.hidden(pil).cpu())                        # tight face crop inside
        x = tf(pil).unsqueeze(0).to(C.DEVICE)
        z = vae32.encode(x.float()).latent_dist.sample() * vae.config.scaling_factor
        lat.append(z.float().squeeze(0).cpu())
        remb.append(idaux.ref_embed(x.float()).squeeze(0).cpu())  # facenet, portrait framing
    del q
    torch.cuda.empty_cache()
    lat = torch.stack(lat)
    remb = torch.stack(remb)
    vae.to(C.DTYPE)

    # ---- trainable set ----
    ip_layers = D.install_decoupled(unet, ip_dim=2048, scale=1.0,
                                    device=C.DEVICE, dtype=torch.float32)
    proj = Projector().to(C.DEVICE)
    unet.enable_gradient_checkpointing(); unet.train()
    sched = DDPMScheduler.from_config(pipe.scheduler.config)
    acp = sched.alphas_cumprod.to(C.DEVICE)
    opt = torch.optim.AdamW(list(proj.parameters()) + list(ip_layers.parameters()),
                            lr=C.IDENTITY["lr"])

    N = len(imgs)
    g = torch.Generator().manual_seed(0)
    for step in range(steps):
        ref = torch.randint(0, N, (bs,), generator=g)
        tgt = torch.randint(0, N, (bs,), generator=g)
        tgt = torch.where(tgt == ref, (tgt + 1) % N, tgt)      # ref != tgt
        hb, mb = pad_batch([hid[i] for i in ref])
        ip = proj(hb.to(C.DEVICE), mb.to(C.DEVICE))
        z = lat[tgt].to(C.DEVICE, C.DTYPE)
        rb = remb[ref].to(C.DEVICE).float()
        noise = torch.randn_like(z)
        t = torch.randint(0, sched.config.num_train_timesteps, (bs,), device=C.DEVICE).long()
        zt = sched.add_noise(z, noise, t)
        D.set_ip_hidden(unet, ip)
        with torch.autocast("cuda", dtype=C.DTYPE):
            pred = unet(zt, t, encoder_hidden_states=pe.repeat(bs, 1, 1),
                        added_cond_kwargs={"text_embeds": pooled.repeat(bs, 1),
                                           "time_ids": add_time.repeat(bs, 1)}).sample
        mse = F.mse_loss(pred.float(), noise.float())
        # identity aux on decoded x0 preview, only where x0 is meaningful (low t)
        m = t < tmax
        if m.any():
            x0 = x0_from_eps(zt[m], pred[m], t[m], acp)
            aux = idaux.loss(x0, rb[m])
        else:
            aux = torch.zeros((), device=C.DEVICE)
        loss = mse + lam * aux
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"step {step:4d}  loss {loss.item():.4f}  mse {mse.item():.4f}  "
                  f"id_cos {1 - aux.item():.3f}")

    C.OUT.mkdir(exist_ok=True)
    out = C.OUT / f"identity_s1_{name}.pt"
    torch.save({"proj": proj.state_dict(), "ip": ip_layers.state_dict(),
                "n_tokens": C.IDENTITY["n_tokens"], "layer": C.IDENTITY["tap_layer"],
                "subject": name}, out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
