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
  scale. IP-Adapter-style. (~22M on SD1.5; **~341M on SDXL** — its 2048-dim
  context makes the per-layer K/V much larger.)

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

**RESOLVED by the ArcFace-cropped re-probe** (`vs/probe_face.py`, 32 identities):

| | AUC | rank-1 |
|---|---|---|
| ArcFace oracle | 0.993 | 0.984 |
| Qwen crop, layer 1 (best) | 0.978 | — |
| Qwen crop, early(1–8) avg | 0.977 | — |
| Qwen crop, late(last 8) avg | 0.954 | — |
| CLIP crop | 0.843 | 0.172 |

The background-confound hypothesis is **refuted**: cropping the face *raises*
Qwen's identity AUC at every layer (the full-vs-crop gap is negative everywhere),
so background was *diluting* the signal, not inflating it. The layers that lean
on background most are the **mid layers** (gap −0.029 @ layer 20), not the early
ones. The early-layer peak is genuine face identity, and Qwen-on-crop (0.978)
nearly matches the ArcFace oracle (0.993).

**Decision:**
- **Tap early (≈ layers 4–8).** Identity content is richest there and survives
  cropping. (Contradicts the original mid-to-late guess.)
- **Anti-copy-collapse is the small 4–16 token resampler bottleneck, NOT layer
  depth.** The spec's reason for mid-to-late (avoid spatial-layout leakage) is a
  generation concern; handle it with the token bottleneck and λ_id, and keep the
  identity-rich early tap.
- **Crop the reference face before feeding Qwen** at train and inference — it
  measurably sharpens identity (cropper already built in `probe_face.py`).
- Exact layer remains a sweep knob for S1/S2 (where copy-collapse manifests).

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
- [x] ArcFace-cropped re-probe — confound refuted; **tap early (≈4–8), crop the
      reference**; Qwen-on-crop 0.978 vs ArcFace 0.993
- [x] S0 — projector + decoupled cross-attention built & wired. Ablation gate
      **passes** (pixel |on-off| 45; coherent conditioned faces). Scale dial works
      to ~0.6–0.7, collapses ≥0.8. Identity not yet *specific* (ArcFace cos≈0) —
      bare denoising loss yields a generic face, exactly as the spec predicted →
      motivates the identity aux loss.
- [x] S1 — identity aux loss + reference≠target pairs. **Identity transfers:**
      ArcFace cos(gen,ref) **0.52** (same-person range) vs S0's ~0, on the
      *independent* oracle (trained facenet, graded ArcFace). Scale dial is
      monotonic, no collapse, and spans identity↔editability (oil-painting style
      emerges at scale 0.3 while identity persists). Limitation: simultaneous
      high-identity-AND-high-edit is weak — fixed training prompt + frontal-only
      LFW. Needs diverse prompts + pose-varied targets (→ S2/S3 data).
- [~] S2 — multi-subject + varied prompts. **Key finding: train on SDXL *base*,
      not Turbo.** Training the denoising loss against the ADD-distilled Turbo UNet
      gave ill-conditioned gradients: 50-subject run collapsed (rank-1 0, gap
      -0.01). Switching to base (infer on Turbo) fixed *generalization* — 12
      subjects, rank-1 **1.0**, gap **+0.27**: different references → different,
      correctly-matched identities. BUT absolute identity strength is still weak
      (cos ~0.3 Turbo / ~0.1 base+CFG vs S1's 0.52) and likeness is modest —
      diluted by 12 subjects, modest training (3000 steps), and low-res LFW
      targets (250px→512: Turbo blurs, base renders sharp). Also a train(CFG-free)
      vs infer(CFG) regime split to reconcile. Mechanism validated; strength needs
      more scale + higher-res/pose-diverse data (films).
      Caveat learned: fixed-seed discriminability metrics can pass while likeness
      is poor — always check absolute cos + visuals.
- [ ] S2.1 — push identity strength: more subjects × more steps on base; reconcile
      CFG regime (ip on conditional pass only, verified); higher-res data.
- [ ] S3 — scale + held-out identities; Pareto curve over the dial.

Implementation: `vs/decoupled.py` (attention), `vs/identity.py` (Qwen ref +
projector), `vs/idloss.py` (TAESD + facenet identity aux), `vs/train_id.py`
(trainer), `vs/gen_id.py` (gate). Config under the `identity` block in
config.json. Differentiable identity = facenet (in-graph); ArcFace/insightface =
independent eval oracle.
