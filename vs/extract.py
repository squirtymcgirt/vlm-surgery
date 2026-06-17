"""Stage 1: precompute (VLM hidden, mask, SD target) for all prompts -> cache.

Dims are read off the real tensors here (no hardcoding), so swapping models in
config.json just works -- the cache records whatever shapes came out."""
import torch
from . import config as C, models, data


def main():
    n_prompts = C.TRAIN["n_prompts"]
    batch = C.TRAIN["extract_batch"]
    surreal_frac = C.TRAIN.get("surreal_frac", 0.5)
    prompts = data.build_prompts(n_prompts, surreal_frac=surreal_frac)
    print(f"{len(prompts)} prompts")
    print(f"  VLM: {C.VLM_PATH}  (layer {C.VLM_LAYER})")
    print(f"  SD : {C.SD_PATH}")
    vlm, tok = models.load_vlm()
    pipe = models.load_sd()

    H, M, T, P = [], [], [], []
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        h, m = models.vlm_hidden(vlm, tok, chunk)
        t, p = models.sd_target(pipe, chunk)
        H.append(h.half().cpu()); M.append(m.half().cpu()); T.append(t.half().cpu())
        if p is not None:
            P.append(p.half().cpu())
        if i % (batch * 10) == 0:
            print(f"  {i+len(chunk)}/{len(prompts)}")

    hidden, mask, target = torch.cat(H), torch.cat(M), torch.cat(T)
    pool = torch.cat(P) if P else None         # SDXL only
    dims = dict(
        vlm_hidden=hidden.shape[-1],            # detected, e.g. 2048
        n_queries=target.shape[1],              # detected, e.g. 77
        sd_hidden=target.shape[-1],             # detected: 1024 (SD) / 2048 (SDXL)
        pooled_dim=(pool.shape[-1] if pool is not None else None),  # 1280 for SDXL
    )
    C.CACHE.mkdir(exist_ok=True)
    torch.save({
        "hidden": hidden, "mask": mask, "target": target, "pool": pool,
        "prompts": prompts, "vlm_layer": C.VLM_LAYER, "dims": dims,
    }, C.FEATURES)
    print(f"saved -> {C.FEATURES}  dims={dims}")


if __name__ == "__main__":
    main()
