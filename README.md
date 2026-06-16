# vlm-surgery

Stitch a frozen **VLM** to a frozen **diffusion model** by training one small
**connector** in between. Text → VLM hidden states → connector → diffusion
conditioning → image. The two big models never change; only the connector learns.

## Pipeline

```
config.json  ──►  extract  ──►  train  ──►  generate
                 (cache the    (learn the   (prompt → image)
                  features)    connector)
```

```bash
uv run python -m vs.extract                 # 1. cache (VLM hidden, SD target) pairs
uv run python -m vs.train                   # 2. train the connector
uv run python -m vs.generate "a photo of a dog"   # 3. make a picture
```

Outputs land in `out/`. The connector trains by regressing the diffusion
model's *own* text-encoder output, so it learns to emit exactly what the frozen
UNet already knows how to consume. Text-only — no image data needed.

## Configuration — `config.json`

Everything swappable lives here. **Tensor dims are NOT configured** — they are
auto-detected from the chosen models during `extract` and flow through the
cache and the connector checkpoint automatically.

| Key | Meaning |
|---|---|
| `vlm.path` | VLM to read hidden states from (local dir or HF id) |
| `vlm.layer` | which hidden-states layer to tap (0 = embeddings) |
| `vlm.max_tokens` | prompt token budget for extraction |
| `sd.path` | diffusion model to drive (local dir or HF id) |
| `connector.depth` / `connector.heads` | connector size |
| `train.*` | prompt count, batch sizes, epochs, lr |
| `generate.steps` | diffusion steps at inference |
| `runtime.device` / `runtime.dtype` | `auto`/`cuda`/`cpu`, `float16`/… |

## Swapping models

Change `vlm.path` or `sd.path`, then **re-run the full pipeline**
(`extract` → `train` → `generate`) — the new dims are detected automatically.

Caveats:
- **`vlm.layer` must be valid** for the new VLM's depth. A 2B model has ~28
  layers; a different model may have fewer. Out-of-range = error.
- **Single-encoder diffusion models only** right now (SD 1.5 / 2.1 / sd-turbo).
  SDXL uses *two* text encoders plus a pooled embedding — the connector and
  `sd_target()` would need to produce that dual conditioning. Not yet wired.
- `cache/features.pt` and `out/connector.pt` are overwritten per run; back them
  up if you want to keep a trained pair around.

## Files

```
config.json       all swappable choices
vs/config.py      loads config.json
vs/models.py      load + extract from the two frozen models
vs/connector.py   the trained net (self-describing checkpoint)
vs/data.py        synthetic training prompts (the known vocabulary)
vs/extract.py     stage 1
vs/train.py       stage 2
vs/generate.py    stage 3
```
