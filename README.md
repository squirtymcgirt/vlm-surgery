# vlm-surgery

Stitch a frozen **VLM** to a frozen **diffusion model** by training one small
**connector** in between. Text → VLM hidden states → connector → diffusion
conditioning → image. The two big models never change; only the connector learns.

---

## Quickstart

```
config.json  ──►  extract  ──►  train  ──►  generate
                 (cache the    (learn the   (prompt → image)
                  features)    connector)
```

```bash
uv run python -m vs.extract                        # 1. cache (VLM hidden, SD target) pairs
uv run python -m vs.train                          # 2. train the connector
uv run python -m vs.generate "a photo of a dog"    # 3. make a picture
```

Outputs land in `out/`. Training is text-only — no image data needed.

## Configuration — `config.json`

Everything swappable lives here. **Tensor dims are NOT configured** — they are
auto-detected from the chosen models during `extract` and flow through the cache
and the connector checkpoint automatically.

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

**Portability:** paths (VLM, diffusion model, LFW) default from `config.json` but
are overridable by env vars (`VLMS_VLM_PATH`, `VLMS_SD_PATH`, `VLMS_LFW`,
`VLMS_CONFIG`) so the repo runs unmodified off-box. For a cloud GPU, see
`runpod/README.md` + `runpod/setup.sh` (~1-hour cold start).

---

# Theory

This section is the "why," in depth. It assumes you're comfortable with linear
algebra and basic neural nets but explains the diffusion- and attention-specific
machinery as it goes.

## 1. The core idea: representation surgery

A text-to-image diffusion model is really two pieces bolted together:

1. A **text encoder** `E` that turns a prompt `y` into a conditioning tensor
   `c = E(y)` — a fixed-shape bundle of vectors.
2. A **denoiser** `ε` (a U-Net) that, given a noisy image and `c`, predicts how
   to denoise it *toward an image that matches `c`*.

The denoiser doesn't understand English. It only understands `c` — vectors in
the text encoder's output space. The prompt is just the thing that *produces*
those vectors. This is the crack we pry open: **if we can manufacture a valid
`c` by some other route, the denoiser will happily render it, no text involved.**

Our other route is a different, frozen model — a VLM — whose internal hidden
states `h` already encode "dog-ness," "redness," "a car," etc., but in *its own
private coordinate system*, incompatible with what the U-Net expects. The
**connector** `f_θ` is a learned change-of-representation:

```
        VLM (frozen)              connector (trained)        U-Net (frozen)
  y ──► h = VLM_ℓ(y) ∈ ℝ^{S×d_v}  ──► ĉ = f_θ(h) ∈ ℝ^{T×d_s} ──► image
                                              ≈
  y ──────────────────────────────────► c = E(y) ∈ ℝ^{T×d_s}   (the target)
```

We never fine-tune the VLM or the diffusion model. The only thing that learns is
the map between their representation spaces. That's the "surgery": we splice two
pre-trained nervous systems together with a thin learned adapter, instead of
growing a new organism.

## 2. Setup and notation

| symbol | meaning | value here |
|---|---|---|
| `y` | a text prompt | e.g. "a photo of a dog" |
| `S` | VLM token-sequence length (padded) | 64 |
| `d_v` | VLM hidden width | 2048 (Qwen3-VL-2B) |
| `ℓ` | which VLM layer we tap | 14 of 28 |
| `h = VLM_ℓ(y) ∈ ℝ^{S×d_v}` | VLM hidden states at layer `ℓ` | the *source* |
| `T` | conditioning token count | 77 |
| `d_s` | diffusion text-embedding width | 1024 (sd-turbo) |
| `c = E(y) ∈ ℝ^{T×d_s}` | what the U-Net actually consumes | the *target* |
| `f_θ` | the connector, params `θ` | the *only* trainable thing |
| `ĉ = f_θ(h)` | connector output | should match `c` |

The two encoders disagree on **everything**: width (2048 vs 1024), sequence
length (variable `S` vs fixed 77), and the meaning of each coordinate. The
connector has to reconcile all three.

## 3. Why a bridge can even exist

It is not obvious that `h` contains enough information to reconstruct `c`, nor
that the relationship is learnable with a small network. Two ideas justify the
bet:

**(a) Shared semantics ⇒ shared geometry.** Both models were trained on
overlapping slices of reality (web text, images-with-captions). A growing body of
work (the "platonic representation" line) observes that sufficiently strong
models trained on the same world converge to *relationally similar* latent
spaces — the cosine geometry of `{dog, cat, wolf}` looks alike across models even
though the raw axes differ. If the two geometries are related by an
approximately smooth map `g` with `c ≈ g(h)` on the concepts we care about, then
a network can approximate `g`.

**(b) The linear/Procrustes sanity check.** The cheapest possible connector is a
single linear map. Pool `h` to one vector per prompt, stack the pooled vectors
into `H ∈ ℝ^{N×d_v}` and the (pooled) targets into `C ∈ ℝ^{N×d_s}`. Least squares

```
W* = argmin_W ‖H W − C‖²_F          (closed form: W* = H⁺ C)
```

tells you how much of the relationship is *already linear*. Even stronger, the
**orthogonal Procrustes** problem asks whether a pure rotation/reflection aligns
them:

```
Ω* = argmin_Ω ‖H Ω − C‖_F   s.t. ΩᵀΩ = I
   = U Vᵀ   where   Hᵀ C = U Σ Vᵀ   (SVD)
```

If a mere isometry gets you a long way, the spaces are *the same shape* up to
orientation — the strongest evidence that surgery will work. The nonlinear
resampler below is the expressive generalization of this probe; it also fixes
the `S ≠ T` shape mismatch that a single matrix can't.

## 4. The connector: a Perceiver resampler

The connector must map a **variable-length** `S×d_v` sequence to a
**fixed** `T×d_s` one. A plain MLP can't (input length varies); naive truncation
throws away tokens. The clean solution is a **Perceiver / Flamingo-style
resampler**: a fixed set of `T` *learned query vectors* that **cross-attend** to
the VLM sequence and pull out exactly `T` summary tokens.

### Cross-attention, concretely

Let `Q ∈ ℝ^{T×d}` be the learned queries (here `d = d_v = 2048`, `T = 77`) and
let the VLM hidden states `h ∈ ℝ^{S×d}` be the context. One attention head with
per-head width `d_h = d/H` computes

```
A   = softmax( (Q W_Q)(h W_K)ᵀ / √d_h  + M )   ∈ ℝ^{T×S}      # attention weights
out = A · (h W_V) · W_O                          ∈ ℝ^{T×d}      # gathered context
```

- `W_Q, W_K, W_V, W_O` are learned projections.
- Row `t` of `A` is a probability distribution over the `S` VLM tokens: it says
  "to fill my t-th output slot, how much should I read from each input token?"
- `M` is the **padding mask**: `M[t,s] = −∞` for padded VLM positions, so
  attention assigns them zero weight. This is why variable real-length prompts
  work — the padding is formally ignored.
- `H` heads run in parallel on slices of the width and are concatenated; that's
  `nn.MultiheadAttention` with `heads=8`.

The key property: **the output length is `T` (the number of queries), regardless
of `S`.** The resampler *resamples* a length-`S` sequence into length-`T`.

### The full block and stack

Each of the `depth` blocks is pre-norm residual:

```
q ← q + MHA( LN(q), LN(h), LN(h) )          # cross-attend to VLM states
q ← q + FFN( LN(q) ),   FFN(x) = W₂ · GELU(W₁ x)   # W₁: d→4d,  W₂: 4d→d
```

After `depth` blocks, a head maps the width to the diffusion space:

```
ĉ = W_out · LN(q),     W_out: d_v → d_s   (2048 → 1024)
```

So the whole connector is `f_θ : ℝ^{S×2048} → ℝ^{77×1024}`. With `depth=4`,
`d=2048` and 4× FFNs it lands around ~200M params — chunky for an MVP, easily
shrinkable by lowering `depth` or working at a narrower internal width.

> **Why learned queries instead of using the VLM tokens directly?** The VLM's
> token positions don't line up with CLIP's 77 slots, and there are a variable
> number of them. The queries are a learned, fixed-size "interrogation" of the
> VLM state — slot `t` learns to go fetch whatever it needs to reconstruct CLIP
> token `t`. It decouples *what we read* from *how many tokens we emit*.

## 5. The training objective: feature-matching distillation

We never render an image during training. Instead we treat the diffusion
model's own text encoder `E` as a **teacher** and train the connector
(`VLM ∘ f_θ`) as a **student** to reproduce the teacher's features. This is
knowledge distillation of the *hint/feature-matching* variety — we match an
internal representation, not a final output.

For each prompt `y_i` we precompute the pair `(h_i, c_i) = (VLM_ℓ(y_i), E(y_i))`
and minimize

```
L(θ) = (1/N) Σ_i [  ‖f_θ(h_i) − c_i‖²_F / (T·d_s)              # MSE term
                  + λ · ( 1 − (1/T) Σ_t cos( f_θ(h_i)_t , c_{i,t} ) ) ]   # cosine term
```

with `λ = 0.1`. Two terms because they constrain different things:

- **MSE** pins the *magnitude and absolute position* of each output vector. But
  it is dominated by high-norm coordinates and by a few high-norm tokens (CLIP's
  start/end tokens carry unusually large norm), so on its own it can get the
  "loud" tokens right and the rest mushy.
- **Cosine distance** pins *direction per token*, scale-free. Direction is what
  the U-Net's cross-attention keys mostly respond to, so this term directly
  protects semantic content.

Together: MSE gets you into the right neighborhood, cosine sharpens the meaning.
Empirically this MVP reaches cosine distance ≈ 0.002 (i.e. ~99.8% directional
agreement with real CLIP embeddings).

### Why matching `E` is enough — the distillation argument

The frozen denoiser is a function `ε_φ(x_t, t, c)`. It was trained so that when
`c = E(y)` is a *real* CLIP embedding, iterated denoising yields an image
matching `y`. We don't change `ε_φ` at all. We only make `ĉ = f_θ(h) ≈ E(y)`.
Because `ε_φ` is continuous (in practice Lipschitz) in its conditioning
argument,

```
‖ĉ − c‖ small   ⇒   ‖ε_φ(x_t,t,ĉ) − ε_φ(x_t,t,c)‖ small   ⇒   image ≈ the real-prompt image.
```

So driving the feature-matching loss down *is* driving the generated image
toward what the genuine text prompt would have produced. The quality gap you see
between a connector image and the native-text baseline is, almost exactly, the
residual `‖ĉ − c‖` viewed through the U-Net's sensitivity.

## 6. How the embedding actually steers the image

A quick grounding in the diffusion machinery so "the U-Net consumes `c`" isn't a
black box.

**Forward (noising) process.** Training corrupts a clean image `x_0` to
`x_t = √(ᾱ_t)·x_0 + √(1−ᾱ_t)·ε`, `ε ∼ N(0, I)`, where `ᾱ_t` decays with the
timestep `t`. The network learns to predict the noise: minimize
`E‖ε − ε_φ(x_t, t, c)‖²`.

**Where `c` enters.** Inside the U-Net are **cross-attention** layers. The image
features are the queries; **`c` supplies the keys and values**:

```
Attn( z W_Q ,  c W_K ,  c W_V )      z = image feature tokens,  c = our 77×1024
```

This is the *same* operation as in §4, pointed the other way: the image asks "for
this spatial location, which parts of the conditioning are relevant?" That is
the literal, physical place our `77×1024` tensor acts on the picture. A good
`ĉ` puts dog-content in the keys/values; the U-Net's attention then paints a dog.

**Sampling.** Start from pure noise `x_T`, repeatedly apply `ε_φ(·, t, c)` to
step `t → t−1`, and out comes an image. With normal models that's 25–50 steps;
with sd-turbo it's 1–4 (next section).

## 7. sd-turbo, few-step sampling, and `guidance_scale = 0`

Standard diffusion uses **classifier-free guidance (CFG)** to sharpen prompt
adherence by extrapolating between a conditional and an unconditional prediction:

```
ε̃ = ε_φ(x_t,t,∅) + w·( ε_φ(x_t,t,c) − ε_φ(x_t,t,∅) )
```

where `∅` is the embedding of the empty prompt and `w` is the guidance scale.

**sd-turbo** is distilled with *Adversarial Diffusion Distillation (ADD)*: a
student trained to denoise in 1–4 steps and tuned to run **without CFG**
(`w = 0`). With `w = 0` the unconditional branch drops out entirely, so we set
`guidance_scale=0.0` and the connector only ever needs to produce the
**conditional** `c`. This is why the MVP is so fast to iterate: a single forward
of the connector plus ~4 U-Net steps.

> If you later switch to a CFG model (`w > 0`), the connector still only feeds
> the conditional pass; the `∅` pass should use the diffusion model's *native*
> empty-prompt embedding, not a connector output.

## 8. What surgery can — and cannot — carry

The connector is not omnipotent, and the limits are precise.

**Decodability bound (source side).** `ĉ` is a function of `h = VLM_ℓ(y)` alone.
If some attribute of `y` is *not linearly/forwardly recoverable from layer `ℓ`*,
no connector can convey it. Different layers expose different things (shallow =
surface/lexical, deep = abstract/semantic), which is exactly why `vlm.layer` is a
knob — and why per-layer diagnostics (e.g. diff-of-means probes) are the
principled way to choose it instead of guessing.

**Subspace bound (target side).** The U-Net only "listens" to the component of
`c` that lies in the directions its cross-attention `W_K, W_V` actually read.
Call that effective subspace `𝒞 ⊂ ℝ^{T×d_s}`. The image depends only on the
projection `Proj_𝒞(ĉ)`. A concept whose CLIP representation lies largely
*outside* `𝒞` cannot be expressed no matter how good the connector is —
conditioning is a **subspace**, not a free-form channel. Practically this means:
don't regularize the connector toward targets the U-Net physically can't act on,
and don't expect the connector to add information the diffusion model never had.

**Coverage bound (data side).** The connector only learns the map on the support
of the training prompts. Ours sees ~120 nouns × templates, so it interpolates
beautifully within that world and falls apart outside it ("a trombone" → mush).
Broadening the prompt distribution broadens the usable vocabulary; it does not
change the two bounds above.

---

## Swapping models

Change `vlm.path` or `sd.path`, then **re-run the full pipeline**
(`extract` → `train` → `generate`) — the new dims are detected automatically.

Each diffusion model gets its **own** tagged cache + connector
(`cache/features_<sd>.pt`, `out/connector_<sd>.pt`), so swapping SD targets back
and forth doesn't clobber a trained connector.

Caveat:
- **`vlm.layer` must be valid** for the new VLM's depth. A 2B model here has 28
  layers; a different model may have fewer. Out-of-range = error.

### Single-encoder (SD 1.5 / 2.1 / sd-turbo) vs SDXL — both supported

The code auto-detects which kind of diffusion model `sd.path` points at (SDXL
carries a second text encoder) and adapts. No code changes to switch — just the
path.

**SDXL's conditioning is richer** than sd-turbo's single `77×1024` tensor:

- **Two text encoders.** CLIP ViT-L (`d=768`) and OpenCLIP ViT-bigG (`d=1280`)
  are concatenated feature-wise into a sequence `c_seq ∈ ℝ^{77×2048}`.
- **A pooled vector.** bigG also emits a pooled `c_pool ∈ ℝ^{1280}` that is *not*
  a sequence — it's folded (with size/crop micro-conditioning) into the timestep
  embedding.
- **Micro-conditioning.** Original size, crop top-left, and target size are
  Fourier-embedded alongside `c_pool`. Not text-derived → we pass diffusers'
  defaults at generation.

So the connector grows a **second output head**, gated on `pooled_dim`:

```
f_θ(h) → ( ĉ_seq ∈ ℝ^{77×2048},  ĉ_pool ∈ ℝ^{1280} )
```

Mechanically, one extra learned **pool query** is appended to the resampler's
query set; it cross-attends to the VLM states like the others, then projects
through its own head to `c_pool`. Training regresses both targets against SDXL's
`encode_prompt` outputs (`prompt_embeds`, `pooled_prompt_embeds`) with a summed
loss; generation passes both plus default `added_cond_kwargs` sizes. When
`pooled_dim` is `None` (single-encoder models) the pool query/head simply don't
exist and the connector behaves exactly as before — fully backward compatible.

---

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
