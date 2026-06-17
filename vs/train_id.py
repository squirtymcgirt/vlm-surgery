"""S0 — overfit ONE subject to prove the identity path is wired through.

Frozen: Qwen, SDXL-Turbo UNet/VAE/text encoders. Trainable: the identity
projector + the decoupled to_k_ip/to_v_ip. Standard denoising (epsilon) loss on
the subject's images, conditioned on a fixed text prompt + identity tokens.

S0 uses reference = target (no pose change, no aug) on purpose: the only question
is whether ablating the identity tokens changes the output (gate in gen_id.py).
Augmentation / pose variation / many subjects come at S1+.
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

LFW = Path("/media/dad/Train/Datasets/Labeled-Faces-in-the-Wild/"
           "lfw-deepfunneled/lfw-deepfunneled")


def subject_images(name, k=12):
    return sorted((LFW / name).glob("*.jpg"))[:k]


def main(name="Colin_Powell", steps=None):
    size = C.IDENTITY["image_size"]
    bs = C.IDENTITY["batch"]
    steps = int(steps) if steps is not None else C.IDENTITY["steps"]
    print(f"S0 overfit subject={name}  size={size}  steps={steps}")

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=C.DTYPE).to(C.DEVICE)
    pipe.set_progress_bar_config(disable=True)
    unet, vae = pipe.unet, pipe.vae
    for m in (unet, vae, pipe.text_encoder, pipe.text_encoder_2):
        m.requires_grad_(False)

    # fixed text path
    pe, _, pooled, _ = pipe.encode_prompt(
        prompt=C.IDENTITY["prompt"], prompt_2=None, device=C.DEVICE,
        num_images_per_prompt=1, do_classifier_free_guidance=False)
    add_time = torch.tensor([[size, size, 0, 0, size, size]],
                            device=C.DEVICE, dtype=C.DTYPE)

    # ---- precompute (frozen): qwen identity hidden + target latents ----
    imgs = subject_images(name)
    print(f"{len(imgs)} images; precomputing qwen hidden + vae latents...")
    q = QwenRef()
    vae32 = vae.to(torch.float32)                       # fp16 SDXL VAE can NaN
    tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(),
                    T.Normalize([0.5] * 3, [0.5] * 3)])
    hid, lat = [], []
    for p in imgs:
        pil = Image.open(p).convert("RGB")
        hid.append(q.hidden(pil).cpu())
        x = tf(pil).unsqueeze(0).to(C.DEVICE, torch.float32)
        z = vae32.encode(x).latent_dist.sample() * vae.config.scaling_factor
        lat.append(z.squeeze(0).cpu())
    del q
    torch.cuda.empty_cache()
    lat = torch.stack(lat)                              # [N,4,64,64]
    vae.to(C.DTYPE)

    # ---- trainable set ----
    ip_layers = D.install_decoupled(unet, ip_dim=2048, scale=1.0,
                                    device=C.DEVICE, dtype=torch.float32)
    proj = Projector().to(C.DEVICE)
    unet.enable_gradient_checkpointing(); unet.train()
    sched = DDPMScheduler.from_config(pipe.scheduler.config)
    params = list(proj.parameters()) + list(ip_layers.parameters())
    opt = torch.optim.AdamW(params, lr=C.IDENTITY["lr"])
    print(f"trainable: projector {sum(p.numel() for p in proj.parameters())/1e6:.0f}M "
          f"+ ip {sum(p.numel() for p in ip_layers.parameters())/1e6:.0f}M")

    N = len(imgs)
    for step in range(steps):
        idx = torch.randint(0, N, (min(bs, N),))
        hb, mb = pad_batch([hid[i] for i in idx])
        ip = proj(hb.to(C.DEVICE), mb.to(C.DEVICE))    # [b,n_tok,2048]
        z = lat[idx].to(C.DEVICE, C.DTYPE)
        noise = torch.randn_like(z)
        t = torch.randint(0, sched.config.num_train_timesteps, (len(idx),),
                          device=C.DEVICE).long()
        zt = sched.add_noise(z, noise, t)
        D.set_ip_hidden(unet, ip)
        with torch.autocast("cuda", dtype=C.DTYPE):
            pred = unet(
                zt, t, encoder_hidden_states=pe.repeat(len(idx), 1, 1),
                added_cond_kwargs={"text_embeds": pooled.repeat(len(idx), 1),
                                   "time_ids": add_time.repeat(len(idx), 1)},
            ).sample
        loss = F.mse_loss(pred.float(), noise.float())
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"step {step:4d}  loss {loss.item():.4f}")

    C.OUT.mkdir(exist_ok=True)
    out = C.OUT / f"identity_s0_{name}.pt"
    torch.save({"proj": proj.state_dict(), "ip": ip_layers.state_dict(),
                "n_tokens": C.IDENTITY["n_tokens"], "layer": C.IDENTITY["tap_layer"],
                "subject": name}, out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
