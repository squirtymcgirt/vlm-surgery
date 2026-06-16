# Route 3 — Reference-conditioned generation through the VLM

**The bet:** identity becomes *data, not weights*. Show Qwen a reference photo at
inference; the VLM encodes the subject; a trained bridge maps that into the
diffusion model's conditioning via IP-Adapter-style decoupled cross-attention.
A new subject needs **zero training** — you train the bridge **once**, across
many identities, on the operation "carry this subject's identity into the
output." Generalizes zero-shot to unseen faces.

**North star:** held-out identity performance. If train identities work and
held-out don't, this is route 1 (per-subject fine-tune) wearing a coat — the fix
is more identity *diversity*, not more steps.

---

## Architecture

```
 reference img ─► Qwen (frozen) ─► hidden states @ visual-token positions
                                          │
                            identity projector (TRAINED): Perceiver
                            resampler → 4–16 identity tokens
                                          │
 target prompt ─► text path (frozen translator) ─┐        │
                                                 ▼        ▼
                              SDXL-Turbo UNet (frozen) with
                              DECOUPLED cross-attention (TRAINED K/V
                              for identity tokens, summed w/ text attn,
                              gated by scale λ) ─► image
```

**Trainable (everything else frozen):**
- **Identity projector** — tap Qwen hidden states at the reference image's
  visual-token positions, Perceiver-style resampler down to a *small* fixed set
  of **4–16 identity tokens**. Small is deliberate: it caps how much spatial
  layout can leak, forcing abstraction of *identity* rather than a copy of the
  reference.
- **Decoupled cross-attention** in the UNet — parallel K/V projections for the
  identity tokens, summed with the existing text cross-attn output, gated by a
  scale. ~22M params, IP-Adapter-style.

**Frozen:** Qwen (all of it), base UNet, VAE, and the existing dog/cat text-path
translator. Text flows through the text path; identity flows through the new
path; they meet at decoupled attention.

**Do NOT** concat identity onto the text token sequence and reuse one attention —
text and image conditioning compete and identity loses. Decoupling is the point.
The decoupled scale λ becomes a free **inference-time dial** over identity vs
editability (same shape as the obsession dial).

> Ambitious variant (later): feed reference image *and* target prompt jointly
> into Qwen so identity tokens come out prompt-aware (the VLM does the binding).
> Higher ceiling, harder to stabilize. Build decoupled first; migrate if the
> projector saturates.

---

## Tap layer — refined by our probe

The spec suggested a **mid-to-late** layer. Our identity-decodability probe
(`vs/probe.py`, LFW) measured where identity actually lives:

- Identity is decodable at **every** layer (verification AUC 0.93–0.97).
- It **peaks early** (layers 1–8 ≈ 0.97) and decays with depth (layer 28 ≈ 0.93).

These aren't in conflict, and the reconciliation matters:

- The early-layer peak is **suspected to be partly the LFW same-session
  confound** — early layers retain low-level photo statistics (lighting, crop,
  background) that correlate with same-session images. That's *exactly* the
  signal we do NOT want (it drives copy-collapse / background leak).
- Mid-to-late layers are more abstracted: marginally lower raw separability, but
  plausibly **cleaner, more pose/background-invariant** identity — what
  generalizes.

**Decision:** treat the tap layer as a swept hyperparameter; **lean mid (≈8–16)**
as the default. **Settle it empirically** by re-running the probe on
**ArcFace-cropped faces** (background removed): if the early-layer advantage
*flattens*, the confound is confirmed and mid-to-late is safe; if it *persists*,
identity genuinely concentrates early and we tap there.

---

## Data unit

`(reference image of S, target image of S in a different pose/scene/light,
target caption)`. The reference↔target variation **is** the training signal — it
separates identity (invariant) from configuration (variant).

- **Reference ≈ target → trivial copy.** Augment the reference hard (crop,
  jitter, flip, mild rotate) so pixels aren't transferable — only identity is.
- **Need many identities, not many images.** Hundreds–thousands of *subjects*
  minimum, or it memorizes a closed set instead of learning the operation.
  **Video frames are ideal free pairs** (same character, different pose,
  auto-aligned).

---

## Loss

- **Primary:** standard denoising / v-objective on the target latent,
  conditioned on reference + prompt. Same objective IP-Adapter trains on. Train
  at base diffusion loss; infer in Turbo's few steps — **no
  backprop-through-sampling**.
- **Identity auxiliary** (the diffusion loss alone underweights small subject
  regions): on a decoded **x0-preview** (Turbo's 1-step x0 is good enough),
  compute identity cosine on a **crop** of the subject (not the full frame, or
  you reward background copy):
  - **faces →** ArcFace cosine (insightface).
  - **stylized/anime →** DINOv3 / SigLIP2 cosine on the subject crop.
- **λ_id is the knob that matters.** Too high → copy collapse (reference
  pose/background reproduced, prompt ignored). Too low → "vaguely resembles."
  This identity-vs-editability tension is the central failure mode.

---

## Staged bring-up (each stage has a hard gate)

| Stage | Setup | Gate |
|---|---|---|
| **S0** | overfit one subject, reference = target | **Ablating the identity tokens changes the output.** If not, conditioning isn't wired through — fix before anything else. |
| **S1** | one subject, reference ≠ target pose | Identity holds while pose follows the prompt. |
| **S2** | ~50 subjects | gen(A) and gen(B) discriminable (cross-identity ArcFace/DINO cosine drops). Confirms it's not averaging into a generic face. |
| **S3** | scale up; eval on **held-out identities** | Held-out identity cosine above threshold while prompt-adherence (SigLIP text-image) stays flat. **Deliverable = the Pareto curve over the scale dial**, not a single number. |

---

## Asset inventory

| Need | Status |
|---|---|
| Qwen3-VL-2B (identity encoder) | ✅ local |
| SDXL-Turbo UNet/VAE | ✅ cached |
| Existing text translator | ✅ `out/connector_sdxl-turbo.pt` |
| ArcFace (face aux + oracle) | ⏳ installing `insightface` |
| DINOv3 ViT-L (stylized aux) | ✅ cached `facebook/dinov3-vitl16` |
| SigLIP2 (prompt-adherence eval) | ✅ cached `google/siglip2-base` |
| Face data for S0–S2 | ✅ LFW local (poses limited but present) |
| Multi-pose / video data for S1–S3 | ⏳ to source (the 23k multi-pose set, or video frames) |

**Bootstrap note:** LFW can carry S0–S2 for faces *today* (no download). The
multi-pose set / video frames matter for S1+ pose variation and S3
generalization.

---

## Status

- [x] Identity-decodability probe — **green light** (Qwen carries identity ≫ CLIP)
- [ ] ArcFace-cropped re-probe — settle the tap layer / kill the confound
- [ ] S0 — projector + decoupled cross-attention wired, ablation gate
- [ ] S1 / S2 / S3
