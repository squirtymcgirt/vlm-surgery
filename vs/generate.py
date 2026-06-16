"""Stage 3: prompt -> VLM -> connector -> sd-turbo -> image. The payoff."""
import sys, re
import torch
from . import config as C, models
from .connector import Connector


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40] or "img"


def main(prompts, steps=None):
    steps = steps or C.GENERATE["steps"]
    vlm, tok = models.load_vlm()
    pipe = models.load_sd()
    net = Connector.load(C.CONNECTOR_CKPT, C.DEVICE)
    net.eval()

    C.OUT.mkdir(exist_ok=True)
    gen = torch.Generator(C.DEVICE).manual_seed(0)
    for p in prompts:
        with torch.no_grad():
            h, m = models.vlm_hidden(vlm, tok, [p])
            seq, pool = net(h.float().to(C.DEVICE), m.float().to(C.DEVICE))
        kw = dict(prompt_embeds=seq.half(), num_inference_steps=steps,
                  guidance_scale=0.0, generator=gen)
        if pool is not None:        # SDXL: also needs the pooled vector
            kw["pooled_prompt_embeds"] = pool.half()
        img = pipe(**kw).images[0]
        path = C.OUT / f"{slug(p)}.png"
        img.save(path)
        print(f"  {p!r} -> {path}")


if __name__ == "__main__":
    args = sys.argv[1:] or ["a photo of a dog"]
    main(args)
