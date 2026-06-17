# Dataset requirements — identity-transfer training sets from film

Spec for the **dataset-maker** tool: extract frames from public-domain films
(first target: *Charade*, 1963), score them with a face detector + recognizer +
pose estimator, cluster by identity, and emit training-ready image sets.

This document defines **what makes an image set "fit for purpose"** for the big
Route 3 training runs (reference-conditioned identity transfer — see
`docs/ROUTE3.md`). It is the acceptance criteria the tool's output must satisfy,
not the tool's internal design.

---

## 0. Why this shape of data (read first)

The model is trained on the unit **(reference image of subject S, target image of
S in a *different* configuration, identity-free caption)**. The variation
*between* reference and target is the entire training signal: it is what teaches
the bridge to separate **identity** (invariant) from **configuration** (pose,
expression, lighting, scene, framing — variant).

What we learned in S1/S2 directly drives these requirements:

- Identity transfers well, but **identity vs editability traded off** because
  training used a *fixed prompt* and *frontal-only* LFW frames. The model never
  saw "same identity, many configurations," so it couldn't learn to hold one and
  vary the other.
- **Films are the fix.** One film = few identities but *many* configurations per
  identity (pose, light, scene, wardrobe, expression across the runtime). Many
  films = many identities. LFW gave breadth (identities), film gives depth
  (within-identity variation). We need both.

So the north-star property of a fit set: **for each identity, a wide spread of
configurations, with clean identity labels, and enough distinct identities (across
films) to generalize to held-out people.**

---

## 1. Definition of "fit for purpose" (checklist)

An emitted dataset is fit for a big run iff **all** of:

- [ ] **Identity-labeled.** Every kept face is assigned to a verified identity
      cluster; clusters are pure (no two people merged) and stable across the film.
- [ ] **Enough subjects.** ≥ target identity count for the run, with a held-out
      identity split reserved (people never seen in training).
- [ ] **Within-identity diversity.** Each kept identity spans multiple pose bins,
      and varied lighting / expression / scene — enough that ref≠target pairs are
      genuinely different configurations, not near-duplicates.
- [ ] **Recognizer-clean.** Every kept face is detectable and yields a stable
      ArcFace embedding (this is both the training aux signal and the eval oracle).
- [ ] **Resolution-adequate.** Face crops are large enough that the training crop
      isn't upscaled garbage.
- [ ] **De-duplicated.** No near-identical frames inflating any identity.
- [ ] **Identity-free captions.** Each target has an attribute caption that
      describes configuration but **never names or describes the person's
      identity** (identity must come only from the reference path).
- [ ] **Provenance + reproducibility.** Source, license, model versions, and
      thresholds recorded; the run is regenerable.
- [ ] **QA report passes** the dataset-level distribution gates (§8).

---

## 2. Per-identity (the "subject") requirements

The subject is the atomic training unit. For an identity cluster to be admitted:

| Property | Requirement | Why |
|---|---|---|
| Usable images | ≥ 10 (admit), 30–200 (good) | Need many ref≠target pairs |
| Pose coverage | frames in ≥ 3 distinct yaw bins (see §3) | Pairs must differ in pose; this is the editability signal |
| Lighting/expression spread | ≥ 2 lighting situations and ≥ 2 expressions where available | Disentangle identity from configuration |
| ≥1 reference-grade image | frontal-ish, sharp, well-lit (§4) | Reference path needs a clean identity anchor |
| Cluster purity | manual/assisted verification; no second person | A polluted cluster teaches "average of two faces" |
| Per-identity cap | downsample to ≤ ~300, **maximizing diversity** not recency | Prevent one character (e.g. the lead) dominating the run |

Pairs are sampled **within** an identity and **must differ in configuration**
(enforce Δyaw ≥ ~15° or different pose bin, and prefer different shot/lighting).
The tool must store enough metadata for the trainer's sampler to enforce this.

---

## 3. Pose requirements (head pose is mandatory)

Estimate head pose **(yaw, pitch, roll)** per face. Pose serves four jobs:
ensure diversity, gate recognizer reliability, drive pair selection, and feed
captions.

- **Yaw bins:** `frontal |yaw|≤15°`, `three-quarter 15–45°`, `profile 45–75°`,
  `extreme >75°`.
- **Reference-grade:** `|yaw| ≤ 30°`, `|pitch| ≤ 20°`, `|roll| ≤ 20°` (ArcFace is
  reliable here).
- **Target-grade:** accept up to `|yaw| ≤ 60°`; `profile` allowed but **tagged**;
  drop `extreme >75°` (recognizer + our face-crop reference encoder degrade).
- A fit identity must populate **≥ 3 yaw bins** so the model sees the same person
  turned different ways.
- *Optional but valuable:* full-body / keypoint pose (sitting, standing, gesture,
  framing) to enrich target configurations and support "pose follows the prompt."

---

## 4. Per-image quality gates

Reject any face that fails (defaults — tune per film grain):

| Gate | Default threshold | Notes |
|---|---|---|
| Detection confidence | ≥ 0.70 (insightface) | Stable detection |
| Face size (min side of bbox) | ≥ 160 px admit; ≥ 256 px good; **≥ 320 px reference-grade** | Training crop is 512²; small faces upscale to mush |
| Sharpness | variance-of-Laplacian over the face region ≥ per-film threshold | Film has motion blur + grain; calibrate per source |
| Exposure | not clipped: <2% pixels at 0 or 255 in the face region; mean luma in a sane band | Period film is often low-key/dark |
| Occlusion | both eyes + nose + mouth landmarks visible; reject hands/objects/heavy shadow over face | Occlusion corrupts identity |
| Single clear subject | one dominant in-focus face; background/crowd faces dropped | Ambiguous pairs pollute clusters |
| No text / transition | reject title cards, credits, subtitles, fades, dissolves, black frames | Not photographic content |
| Recognizer check | ArcFace embedding produced and norm/quality sane | It's our aux + eval signal |

Store the scores (not just pass/fail) so thresholds can be re-tuned without
re-extracting.

---

## 5. Role tagging (reference vs target)

Every kept image is tagged for the role(s) it can play:

- **reference-grade:** clean, frontal-ish, sharp, well-lit, ≥320px — usable as the
  identity anchor fed to Qwen.
- **target-grade:** anything passing §4, including varied/profile/low-key — the
  thing to be generated.

An identity needs ≥1 reference-grade and many target-grade images. The sampler
pairs a reference-grade anchor with a configuration-different target.

---

## 6. Identity clustering requirements

Films ship no identity labels, so identity = cluster of ArcFace embeddings.

- Cluster within a film first; optionally link the **same actor across films**
  (track but keep linkable, since cross-film = same identity, more diversity).
- **Purity over recall:** a cluster merging two people is far worse than splitting
  one — it teaches an averaged face. Verify clusters (assisted now, VL-agent
  later).
- Minimum cluster size to admit: ≥ 10 clean frames.
- **Disguise / wardrobe / makeup robustness — period films do this on purpose
  (*Charade* has disguises and aliases).** Wardrobe/lighting change must NOT split
  one identity; makeup/prosthetics that genuinely change the face SHOULD be
  flagged and excluded from that identity (they break the identity-invariance
  premise). Flag low-confidence cluster members for review.
- Record cluster confidence and the medoid/centroid embedding per identity.

---

## 7. Captioning requirements (identity-free)

Each target needs a caption for the text path. **Hard rule: the caption describes
*configuration*, never *identity*.** No names, no "a man who looks like…", no
identity-revealing descriptors beyond what any portrait prompt would carry.

Caption should cover: shot type (close-up / medium / wide), head pose / gaze
direction, expression, lighting (key direction, high/low key), wardrobe, scene /
background, and **color vs black-and-white**. Deterministic attribute tags are
fine to start; VL-agent free-text captions later. Store both the structured
attributes and any free-text caption.

> Rationale: identity flows only through the reference. If captions leak identity,
> the model learns to read it from text and the whole route collapses to a normal
> text-to-image model.

---

## 8. Dataset-level requirements (balance, splits, diversity)

- **Identity count:** target ≥ a few hundred identities (across many films) for
  S3 generalization. A single film yields only ~5–15 — plan to fan across many.
- **Held-out split BY IDENTITY:** reserve ≥ 20% of identities entirely out of
  training (never-seen people). Splits are by identity, never by image. This is
  the north-star eval (`docs/ROUTE3.md`).
- **Balance:** cap per-identity contribution; track and report the identity-size
  distribution (avoid the lead actor being 60% of the data).
- **Demographic spread:** track gender / apparent age / skin tone and actively
  diversify across films. Single-era Hollywood skews heavily — a fit *dataset*
  (not any single film) must counter this, or the model inherits the bias (and
  ArcFace/our probe both underperform off-distribution).
- **Color:** prefer color sources (SDXL-Turbo is a color model; *Charade* is
  Technicolor). B&W is admissible but must be tagged so the caption says "black
  and white" and the trainer can balance it.
- **No near-duplicates across the set:** temporal dedup within shot (pHash and/or
  ArcFace cosine > ~0.92 → drop) and diversity-maximizing downsample within
  identity.

---

## 9. Temporal sampling & shot handling

- Sample ~1 frame / 2–3 s as a baseline, then refine with **shot detection**
  (e.g. PySceneDetect): ≥1 candidate per shot, cap per shot, never over-sample one
  long static shot.
- Spread samples across the runtime so an identity's frames come from many scenes,
  not one sequence.

---

## 10. Per-image metadata (sidecar) — required fields

Each kept image gets a sidecar record:

```
source: {film, year, frame_index, timecode, shot_id, license, provenance_url}
face:   {bbox, landmarks5, head_pose:{yaw,pitch,roll}}
embeds: {arcface: <vec or store-ref>, recognizer_model_version}
quality:{det_conf, face_px, sharpness, exposure, occlusion, eyes_open}
identity:{cluster_id, cluster_confidence}
roles:  {reference_grade: bool, target_grade: bool, pose_bin}
caption:{attributes:{shot,pose,gaze,expression,lighting,wardrobe,scene,color},
         text: <optional free-text>}
crop:   {full_frame_path, subject_crop_path}   # see §11
pipeline:{tool_version, thresholds_id, extraction_params, seed}
```

---

## 11. Output format & layout

- **Crops:** store the **full frame** AND a **subject-centered square crop ≥ 512²**
  (head-and-shoulders framing, face not necessarily centered in the source film).
  The trainer consumes the subject crop; the full frame is kept for re-cropping /
  captioning / audit.
- **Layout:**
  ```
  dataset_vN/
    identities/<cluster_id>/<img>.png + <img>.json
    manifest.parquet            # one row per image, all metadata flattened
    identities.json             # per-identity summary: counts, pose coverage, split
    splits.json                 # train / val / held-out, BY IDENTITY
    sources/<film>.json         # license, provenance, extraction params, versions
    qa_report.html|md           # §8 distributions + pass/fail gates
  ```
- **Reproducibility:** record tool version, model versions (detector / recognizer
  / pose / captioner), every threshold, and seeds. A dataset version is immutable;
  changes bump `vN`.

---

## 12. Anti-requirements (explicitly exclude / flag)

- Motion-blurred or out-of-focus faces.
- Profiles beyond ~75° yaw; faces with key landmarks occluded.
- Multiple overlapping/ambiguous faces in the crop.
- Title cards, credits, subtitles, text overlays, fades, dissolves, black frames.
- Near-duplicate frames (same shot, near-identical pose).
- **Disguise/prosthetic/makeup frames that change the actual face** (flag, keep
  out of that identity).
- Background / crowd / out-of-focus faces — keep only prominent in-focus subjects.
- Captions that leak identity (names, era, "the famous…", look-alike phrasing).

---

## 13. QA report (how we *measure* fitness)

The tool must emit a per-source and per-dataset report so fitness is checkable
without eyeballing thousands of crops:

- identity count; identity-size distribution (histogram + Gini/cap check);
- per-identity pose-bin coverage (how many identities hit ≥3 bins);
- quality histograms (face px, sharpness, exposure);
- dedup stats (frames in → kept out);
- cluster purity spot-checks (nearest-cross-cluster cosine);
- demographic distribution (as estimable);
- color/BW split;
- train/val/held-out identity counts;
- final **PASS/FAIL against the §1 checklist**.

---

## 14. Roadmap note (deterministic now → VL agents later)

Phase 1 is deterministic and reproducible: detector + recognizer + pose estimator
+ pHash + clustering + attribute-tag captions. Phase 2 swaps in local VL agents
for the judgment calls that deterministic heuristics do poorly — caption quality,
disguise/identity-change detection, occlusion/"is this a good portrait" scoring,
and cluster verification. Keep these as **pluggable scorers** behind the same
schema so the dataset format is stable across both phases.
