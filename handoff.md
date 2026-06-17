# vlm-surgery — handoff

Snapshot of state, decisions, and next actions so anyone (human or agent) can pick
this up cold. Last updated at commit `d8ddc8e`.

## What this project is

Stitch a **frozen VLM (Qwen3-VL-2B)** to a **frozen diffusion model** with one
small **trained connector** in between. Two tracks:

1. **Text→image MVP** (done): text → Qwen hidden states → connector → diffusion
   conditioning → image. Works on sd-turbo and sdxl-turbo. (`vs/extract.py`,
   `vs/train.py`, `vs/generate.py`)
2. **Route 3 — reference-conditioned identity transfer** (active): show Qwen a
   reference face, a trained bridge maps it into IP-Adapter-style decoupled
   cross-attention, the diffusion model renders *that person*. Identity is data,
   not weights. Full plan + staged gates in `docs/ROUTE3.md`.

## Status by stage (Route 3)

| Stage | State | Result |
|---|---|---|
| Identity probe | ✅ | Qwen carries identity ≈ ArcFace; tap **early layers (~4–8)**, crop the reference. (`vs/probe.py`, `vs/probe_face.py`) |
| S0 (wiring) | ✅ | Decoupled cross-attn + projector wired; ablation gate passed. |
| S1 (1 subject) | ✅ | Identity transfers — Colin Powell, ArcFace cos **0.52**. Aux loss (TAESD+facenet) was the key. |
| S2 (multi-subject) | ⚠️ in progress | See below — two compromised runs, now resetting on SD 1.5. |

## The S2 saga (important — don't repeat these)

1. **sdxl-turbo training, 50 subjects → FAILED** (rank-1 0, gap −0.01). Cause:
   training the denoising loss against the **ADD-distilled Turbo UNet** gives
   ill-conditioned gradients. **Never train against a distilled/turbo model.**
2. **sdxl-BASE training, 12 subjects → metric passed, visuals bad.** rank-1 1.0 /
   gap +0.27, but faces were weak/doubled and identity cos only ~0.3. Two causes:
   - **Resolution bug:** SDXL base is **native 1024**; it was run at **512**,
     which doubles/garbles output. **Match resolution to the model (SDXL=1024,
     SD1.5=512).**
   - A fixed-seed eval inflated the discriminability metric. **Use per-subject
     seeds** (now fixed in `eval_s2.py`).
3. **Decision: reset on SD 1.5.** Non-distilled, 512-native (matches LFW's low
   res), single 768-dim encoder, no pooled/micro-conditioning, fp16-VAE-safe, and
   IP-Adapter's proven home. Code is now **model-agnostic** (auto-detects SD1.5 vs
   SDXL). **SD 1.5 has not been trained yet** — that's the next run.

## Hard-won gotchas (read before running)

- Train on a **non-distilled** model (SD 1.5 base, or SDXL base). Turbo only for
  inference.
- **Resolution must match the model's native size.**
- SDXL fp16 **VAE encode NaNs** → encode in fp32 (handled in `train_id.py`).
- **CFG inference:** identity tokens go on the **conditional pass only**
  (`[zeros, tok]`), or they cancel in the guidance subtraction (handled in
  `eval_s2.py`).
- Discriminability metrics can pass while likeness is poor — always check
  absolute ArcFace cos **and** the actual images.

## The pod

- **RunPod RTX 4090, 24 GB, driver 580 / CUDA 13.0**, `/workspace` persistent
  network volume. CUDA 13 → the pinned cu130 torch works directly (no fallback).
- **Direct SSH (use this):** `ssh root@213.173.109.208 -p 10521 -i ~/.ssh/id_ed25519`
  — supports exec + scp. The proxy `ssh.runpod.io` needs a PTY and is unreliable
  for scripted commands.
- Repo cloned to **`/workspace/vlm-surgery`** at commit **`c0e3e8f`** (one behind).
- `runpod/setup.sh` was launched (log: `/workspace/setup.log`). **State
  UNVERIFIED** — last seen downloading torch deps; it may have finished, stalled
  (the LFW UMass URL can hang), or still be running. **Check the log first.**
- ⚠️ **Billing is hourly.** Stop the pod when idle; `/workspace` persists.

## Next actions (in order)

1. **Verify the pod setup:**
   `ssh … 'pgrep -f setup.sh && echo RUNNING || echo DONE; tail -20 /workspace/setup.log'`
   If LFW stalled, re-run just that or set `VLMS_LFW` to data already present.
2. **Update the pod's code to the SD 1.5 refactor:**
   `cd /workspace/vlm-surgery && git pull`   (gets `d8ddc8e`)
3. **Run SD 1.5 S2 training** (auto-downloads SD 1.5 ~4 GB on first run):
   `export HF_HOME=/workspace/hf VLMS_VLM_PATH=Qwen/Qwen3-VL-2B-Instruct VLMS_LFW=/workspace/data/lfw/lfw-deepfunneled/lfw-deepfunneled`
   `uv run python -m vs.train_id`   (12 subjects, 3000 steps, batch 4 @ 512)
4. **Gate it:** `uv run python -m vs.eval_s2 10 1.0` — want same-subject cos high,
   cross-subject low, high rank-1, **and** generations that visually look like the
   people (the bar S2 hasn't cleared yet).
5. If identity is still weak: more subjects × more steps; then move to the
   **film dataset** (higher-res, pose-diverse — see `requirements.md`) which is the
   real lever for strength + editability.

## Config knobs (`config.json` → `identity`)

`train_model` (SD1.5 id), `image_size` (512), `batch` (4), `steps` (3000),
`n_subjects` (12), `tap_layer` (6), `n_tokens` (8), `id_lambda` (0.6),
`aux_tmax` (600), `infer_steps`/`infer_guidance`. Paths are env-overridable
(`VLMS_VLM_PATH`, `VLMS_LFW`, `VLMS_SD_PATH`) — see `runpod/README.md`.

## Repo map

```
vs/extract|train|generate.py   text->image MVP
vs/probe.py, probe_face.py     identity-decodability probe (+ ArcFace oracle)
vs/connector.py                Perceiver resampler (shared)
vs/decoupled.py                IP-Adapter decoupled cross-attention
vs/identity.py                 Qwen reference encoder + Projector
vs/idloss.py                   TAESD + facenet identity aux loss
vs/train_id.py                 Route 3 trainer (model-agnostic)
vs/eval_s2.py, gen_id.py       Route 3 gates
docs/ROUTE3.md                 full design + staged gates
requirements.md                dataset spec (film -> identity sets)
runpod/                        setup.sh + README (cold start)
```
