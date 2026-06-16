"""Stage 2: train the connector to regress SD's conditioning. Tiny + fast.

Connector dims come from the feature cache (whatever models produced it);
connector depth/heads and training schedule come from config.json."""
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from . import config as C
from .connector import Connector


def loss_fn(pred, tgt):
    # MSE keeps magnitude right; cosine keeps direction right.
    mse = F.mse_loss(pred, tgt)
    cos = 1 - F.cosine_similarity(pred, tgt, dim=-1).mean()
    return mse + 0.1 * cos, mse, cos


def main():
    epochs = C.TRAIN["epochs"]
    batch = C.TRAIN["batch"]
    lr = C.TRAIN["lr"]

    d = torch.load(C.FEATURES)
    ds = TensorDataset(d["hidden"], d["mask"], d["target"])
    dl = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True)
    print(f"train on {len(ds)} pairs (layer {d['vlm_layer']}, dims {d['dims']})")

    net = Connector(**d["dims"], **C.CONNECTOR).to(C.DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dl))
    print(f"connector params: {sum(p.numel() for p in net.parameters())/1e6:.1f}M")

    net.train()
    for ep in range(epochs):
        tot = m = c = 0.0
        for h, mask, t in dl:
            h, mask, t = h.float().to(C.DEVICE), mask.float().to(C.DEVICE), t.float().to(C.DEVICE)
            pred = net(h, mask)
            l, mse, cos = loss_fn(pred, t)
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
            tot += l.item(); m += mse.item(); c += cos.item()
        if ep % 10 == 0 or ep == epochs - 1:
            n = len(dl)
            print(f"ep {ep:3d}  loss {tot/n:.4f}  mse {m/n:.4f}  cos_dist {c/n:.4f}")

    C.OUT.mkdir(exist_ok=True)
    net.save(C.CONNECTOR_CKPT)
    print(f"saved -> {C.CONNECTOR_CKPT}")


if __name__ == "__main__":
    main()
