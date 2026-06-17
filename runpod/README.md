# Running vlm-surgery on RunPod

A fresh pod is a ~1-hour cold start. The only two friction points are the
**CUDA/torch wheel** and **paths** — paths are now fully env-driven, so the wheel
is the only thing to get right when picking a pod.

## 1. Pod requirements

- **GPU:** ≥ 24 GB VRAM (training peaks ~18–20 GB). RTX 4090 / A5000 / A6000 /
  A100 all fine. The 3090-class dev box used 24 GB.
- **Driver / CUDA:** any recent base image works — `setup.sh` auto-matches torch
  to the pod's driver (see §4). The default `cuda12.4.1-devel` image is fine.
- **Volume:** mount a persistent volume at `/workspace` so multi-GB model
  downloads survive restarts.

## 2. Cold start

```bash
git clone <your-remote> vlm-surgery && cd vlm-surgery
bash runpod/setup.sh
```

`setup.sh` installs uv, syncs deps, points caches at `/workspace`, downloads the
Qwen VLM + LFW, and runs a CUDA sanity check. Diffusion models (sdxl-turbo,
sdxl-base), ArcFace (insightface), and facenet auto-download on first use.

Then export the env vars it prints (or source `.env.example` after editing) and:

```bash
uv run python -m vs.generate "a photo of a dog"   # text->image MVP
uv run python -m vs.probe 8 4                      # identity-decodability probe
```

## 3. Environment variables (override config.json — no code edits)

| Var | Purpose | Pod value |
|---|---|---|
| `HF_HOME` | HF model cache (persist on volume) | `/workspace/hf` |
| `TORCH_HOME` | torch-hub weights (facenet) | `/workspace/torch` |
| `VLMS_VLM_PATH` | Qwen VLM (local dir **or** HF id) | `Qwen/Qwen3-VL-2B-Instruct` |
| `VLMS_SD_PATH` | diffusion model | (default `stabilityai/sdxl-turbo`) |
| `VLMS_LFW` | LFW deep-funneled root | `/workspace/data/lfw/...` |
| `VLMS_CONFIG` | use an alternate config json | (optional) |

Everything else stays in `config.json`.

## 4. CUDA / torch — auto-matched

`setup.sh` step 4 handles this automatically: it tries the pinned cu130 wheel,
and if the pod's driver is older it reads the driver's max CUDA from `nvidia-smi`
and reinstalls torch for the matching wheel (cu124 / cu126 / cu128 / cu130). So
**any base image works** — pick whatever's convenient (the default
`runpod/pytorch:*-cuda12.4.1-devel-*` is fine; the bundled torch is ignored,
since we run in a `uv` venv).

Manual override if ever needed:
```bash
uv pip install --reinstall torch torchvision \
  --index-url https://download.pytorch.org/whl/cu124   # match `nvidia-smi` CUDA
```

## 5. What runs where

- **Text→image MVP:** `vs.extract` → `vs.train` → `vs.generate` (sd-turbo / sdxl).
- **Identity probe:** `vs.probe`, `vs.probe_face` (needs `VLMS_LFW`).
- **Route 3 (identity transfer):** `vs.train_id` (trains on `identity.train_model`
  = SDXL-base, infers on Turbo) → `vs.eval_s2` / `vs.gen_id`. See `docs/ROUTE3.md`.

GPU-heavy training is best run in the background (e.g. `nohup ... &` or tmux);
checkpoints land in `out/` (gitignored). Mind that `out/` and `cache/` grow to
several GB — keep them on the volume.
