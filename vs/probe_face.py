"""Hardened identity probe: kill the LFW same-session / background confound.

The quick probe (vs/probe.py) pooled Qwen over the WHOLE image, so its
early-layer identity peak might be low-level photo statistics (lighting, crop,
background) shared by same-session shots -- not identity. Here we:

  1. Detect + tightly crop the face (insightface) -> background removed.
  2. Re-run the Qwen layer sweep on the CROP, beside the FULL frame, so the
     confound shows up directly as the full-vs-crop gap per layer.
  3. Add an ArcFace oracle column (identity-trained upper bound) and a CLIP(crop)
     reference.

Reading it:
  - If Qwen's early-layer advantage FLATTENS on crops -> confound confirmed ->
    tap mid-to-late (cleaner, invariant identity).
  - If it PERSISTS on crops -> identity genuinely concentrates early -> tap there.
  - ArcFace anchors the scale (how much identity Qwen still misses).
"""
import sys
import numpy as np
from PIL import Image
from . import probe


def get_app():
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(320, 320))
    return app


def detect(app, pil, margin=0.3):
    """-> (arcface_emb[512], face_crop PIL) for the largest face, or (None,None)."""
    arr = np.array(pil)[:, :, ::-1]                      # RGB -> BGR for insightface
    faces = app.get(arr)
    if not faces:
        return None, None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    x1, y1, x2, y2 = f.bbox
    w, h = x2 - x1, y2 - y1
    box = (max(0, int(x1 - margin * w)), max(0, int(y1 - margin * h)),
           min(pil.width, int(x2 + margin * w)), min(pil.height, int(y2 + margin * h)))
    return f.normed_embedding.copy(), pil.crop(box)


def main(n_ids=24, per_id=6):
    items = probe.pick_images(n_ids=n_ids, per_id=per_id)
    print("detecting faces (insightface buffalo_l)...")
    app = get_app()

    arc, crops, keep = [], [], []
    for path, lbl in items:
        pil = Image.open(path).convert("RGB")
        emb, crop = detect(app, pil)
        if emb is None:
            continue
        arc.append(emb); crops.append(crop); keep.append((path, lbl))
    labels = [l for _, l in keep]
    print(f"{len(keep)}/{len(items)} faces detected, {len(set(labels))} identities\n")
    arc = np.stack(arc)

    print("ArcFace oracle...")
    aauc, ar1 = probe.verification(arc, labels)
    print("CLIP on crops...")
    clip_c = probe.clip_embeddings(keep, images=crops)
    cauc, cr1 = probe.verification(clip_c, labels)
    print("Qwen on FULL frames (all layers)...")
    qw_full = probe.qwen_layer_embeddings(keep)
    print("Qwen on CROPS (all layers)...")
    qw_crop = probe.qwen_layer_embeddings(keep, images=crops)

    L = qw_full.shape[1]
    full = [probe.verification(qw_full[:, li], labels) for li in range(L)]
    crop = [probe.verification(qw_crop[:, li], labels) for li in range(L)]

    print("\n=== identity verification AUC (rank-1 in parens) ===")
    print(f"{'ArcFace oracle':<16} {aauc:.3f} ({ar1:.3f})")
    print(f"{'CLIP(crop) ref':<16} {cauc:.3f} ({cr1:.3f})\n")
    print(f"{'layer':<8}{'Qwen full':>14}{'Qwen crop':>14}{'  full-crop gap':>16}")
    for li in range(L):
        fa, _ = full[li]; ca, _ = crop[li]
        print(f"{li:<8}{fa:>9.3f}{'':5}{ca:>9.3f}{'':5}{fa-ca:>+12.3f}")

    bf = max(range(L), key=lambda i: full[i][0])
    bc = max(range(L), key=lambda i: crop[i][0])
    print(f"\nbest full layer = {bf} (AUC {full[bf][0]:.3f})")
    print(f"best crop layer = {bc} (AUC {crop[bc][0]:.3f})")
    early = np.mean([crop[i][0] for i in range(1, 9)])
    late = np.mean([crop[i][0] for i in range(L - 8, L)])
    print(f"crop AUC: early(1-8) {early:.3f} vs late(last8) {late:.3f} "
          f"-> {'early still wins' if early - late > 0.01 else 'flattened (confound)'}")


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(*a)
