"""Stage 2: train the connector to regress SD's conditioning. Tiny + fast.

Connector dims come from the feature cache (whatever models produced it);
connector depth/heads and training schedule come from config.json."""
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from . import config as C
from .connector import Connector


def match_loss(pred, tgt):
    # MSE keeps magnitude right; cosine keeps direction right.
    mse = F.mse_loss(pred, tgt)
    cos = 1 - F.cosine_similarity(pred, tgt, dim=-1).mean()
    return mse + 0.1 * cos


def main():
    epochs = C.TRAIN["epochs"]
    batch = C.TRAIN["batch"]
    lr = C.TRAIN["lr"]

    d = torch.load(C.FEATURES)
    has_pool = d.get("pool") is not None
    tensors = [d["hidden"], d["mask"], d["target"]]
    if has_pool:
        tensors.append(d["pool"])
    ds = TensorDataset(*tensors)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True)
    print(f"train on {len(ds)} pairs (layer {d['vlm_layer']}, dims {d['dims']}, "
          f"pooled={'yes' if has_pool else 'no'})")

    net = Connector(**d["dims"], **C.CONNECTOR).to(C.DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dl))
    print(f"connector params: {sum(p.numel() for p in net.parameters())/1e6:.1f}M")

    net.train()
    for ep in range(epochs):
        tot = ls = lp = 0.0
        for row in dl:
            row = [x.float().to(C.DEVICE) for x in row]
            h, mask, t = row[0], row[1], row[2]
            pred_seq, pred_pool = net(h, mask)
            l_seq = match_loss(pred_seq, t)
            l_pool = match_loss(pred_pool, row[3]) if has_pool else None
            l = l_seq + l_pool if has_pool else l_seq
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
            tot += l.item(); ls += l_seq.item(); lp += l_pool.item() if has_pool else 0.0
        if ep % 10 == 0 or ep == epochs - 1:
            n = len(dl)
            print(f"ep {ep:3d}  loss {tot/n:.4f}  seq {ls/n:.4f}  pool {lp/n:.4f}")

    C.OUT.mkdir(exist_ok=True)
    net.save(C.CONNECTOR_CKPT)
    print(f"saved -> {C.CONNECTOR_CKPT}")


if __name__ == "__main__":
    main()
