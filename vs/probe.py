"""Identity-decodability probe.

Question: do Qwen3-VL's hidden states preserve *who a person is*, or do they
abstract a face down to "a man with brown hair"? If identity survives, the
reference-conditioned (IP-Adapter-through-the-VLM) plan is viable.

Method (training-free):
  - Take K identities x M images each from LFW (deep-funneled, pre-aligned).
  - Embed every image two ways:
      * Qwen image-token hidden states, mean-pooled, AT EVERY LAYER (0..L).
      * CLIP image features (what IP-Adapter actually conditions on) -- baseline.
  - Score each embedding as a face verifier: cosine similarity on same-identity
    vs different-identity pairs -> ROC-AUC.  Also rank-1 retrieval accuracy.
  - The best Qwen layer's AUC tells us (a) whether identity is there at all and
    (b) which layer to tap for training.  CLIP is the reference to beat/approach.

AUC ~0.5 = identity is gone (chance).  AUC ->1.0 = cleanly separable.
"""
import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from . import config as C

LFW = Path("/media/dad/Train/Datasets/Labeled-Faces-in-the-Wild/"
           "lfw-deepfunneled/lfw-deepfunneled")
CLIP_PATH = "openai/clip-vit-large-patch14"


# ---- dataset selection --------------------------------------------------
def pick_images(n_ids=40, per_id=8, min_imgs=6, seed=0):
    """Return [(path, identity_index)], a spread of identities w/ enough images."""
    ids = sorted(d for d in LFW.iterdir() if d.is_dir())
    rng = np.random.default_rng(seed)
    usable = [d for d in ids if sum(1 for _ in d.glob("*.jpg")) >= min_imgs]
    # even spread across the alphabet, not just the few famous high-count folks
    idx = np.linspace(0, len(usable) - 1, n_ids).round().astype(int)
    chosen = [usable[i] for i in dict.fromkeys(idx)]
    out = []
    for lbl, d in enumerate(chosen):
        imgs = sorted(d.glob("*.jpg"))
        sel = imgs[:per_id]
        out += [(p, lbl) for p in sel]
    return out


# ---- embedders ----------------------------------------------------------
@torch.no_grad()
def qwen_layer_embeddings(items, images=None):
    """-> array [N, L, d]: per-layer mean-pooled image-token hidden states.

    If `images` (list of PIL) is given, use those instead of opening paths --
    lets callers pass face crops to remove the background confound.
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(C.VLM_PATH)
    model = AutoModelForImageTextToText.from_pretrained(
        C.VLM_PATH, torch_dtype=C.DTYPE, device_map=C.DEVICE).eval()
    img_tok = model.config.image_token_id

    vecs = []
    for i, (path, _) in enumerate(items):
        img = images[i] if images is not None else Image.open(path).convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": "Describe this person's face."}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[img], return_tensors="pt").to(C.DEVICE)
        out = model(**inp, output_hidden_states=True)
        mask = (inp.input_ids[0] == img_tok)            # image-token positions
        # hidden_states: tuple(L+1) each [1, seq, d]
        per_layer = [h[0][mask].float().mean(0) for h in out.hidden_states]
        vecs.append(torch.stack(per_layer).cpu())       # [L+1, d]
        if i % 40 == 0:
            print(f"  qwen {i+1}/{len(items)}")
    return torch.stack(vecs).numpy()                    # [N, L+1, d]


@torch.no_grad()
def clip_embeddings(items, images=None):
    """-> array [N, d]: CLIP image features (IP-Adapter's conditioning).

    Uses the standard CLIP processor (resize 224 + center-crop + CLIP
    normalization) -- the PIL-fallback processor mangles preprocessing.
    If `images` (list of PIL) is given, use those instead of opening paths.
    """
    from transformers import CLIPModel, AutoProcessor
    model = CLIPModel.from_pretrained(CLIP_PATH, torch_dtype=C.DTYPE).to(C.DEVICE).eval()
    proc = AutoProcessor.from_pretrained(CLIP_PATH)
    vecs = []
    for i, (path, _) in enumerate(items):
        img = images[i] if images is not None else Image.open(path).convert("RGB")
        px = proc(images=img, return_tensors="pt").pixel_values.to(C.DEVICE, C.DTYPE)
        f = model.get_image_features(pixel_values=px)[0].float().cpu()
        vecs.append(f)
    return torch.stack(vecs).numpy()                    # [N, d]


# ---- metrics ------------------------------------------------------------
def _auc(scores, labels):
    """ROC-AUC via the Mann-Whitney U rank statistic (no sklearn)."""
    scores, labels = np.asarray(scores), np.asarray(labels).astype(bool)
    order = scores.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def verification(emb, labels, max_neg=20000, seed=0):
    """Cosine-similarity verification AUC + rank-1 retrieval accuracy."""
    emb = np.asarray(emb).reshape(len(emb), -1)         # [N, d]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    labels = np.asarray(labels)
    n = len(emb)
    sim = emb @ emb.T
    iu = np.triu_indices(n, k=1)
    s = sim[iu]
    same = (labels[iu[0]] == labels[iu[1]])
    # balance: all positives + a random equal-ish sample of negatives
    rng = np.random.default_rng(seed)
    pos = np.where(same)[0]
    neg = np.where(~same)[0]
    neg = rng.choice(neg, size=min(len(neg), max(len(pos) * 4, max_neg)), replace=False)
    keep = np.concatenate([pos, neg])
    auc = _auc(s[keep], same[keep])
    # rank-1: nearest neighbour (excluding self) shares identity?
    np.fill_diagonal(sim, -np.inf)
    nn = sim.argmax(1)
    rank1 = (labels[nn] == labels).mean()
    return auc, rank1


def main(n_ids=40, per_id=8):
    items = pick_images(n_ids=n_ids, per_id=per_id)
    labels = [l for _, l in items]
    print(f"{len(items)} images, {len(set(labels))} identities\n")

    print("embedding with CLIP (baseline)...")
    clip = clip_embeddings(items)
    cauc, cr1 = verification(clip, labels)

    print("embedding with Qwen (all layers)...")
    qw = qwen_layer_embeddings(items)                   # [N, L+1, d]
    L = qw.shape[1]
    rows = [(li, *verification(qw[:, li], labels)) for li in range(L)]

    print("\n=== identity verification (cosine) ===")
    print(f"{'embedding':<22} {'AUC':>6} {'rank-1':>7}")
    print(f"{'CLIP ViT-L (ref)':<22} {cauc:>6.3f} {cr1:>7.3f}")
    best = max(rows, key=lambda r: r[1])
    for li, auc, r1 in rows:
        star = "  <-- best" if li == best[0] else ""
        print(f"{'Qwen layer '+str(li):<22} {auc:>6.3f} {r1:>7.3f}{star}")
    print(f"\nbest Qwen layer = {best[0]}  (AUC {best[1]:.3f}, rank-1 {best[2]:.3f})")
    print("interpretation: AUC~0.5 identity gone; ->1.0 cleanly decodable.")


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(*a)
