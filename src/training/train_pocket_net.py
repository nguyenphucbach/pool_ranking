"""A small network that watches the pocket where a ball was lost (src/training/pocket_clips.py) and, with the
candidate's learn_pots features, says whether the ball was potted.

    python src/training/train_pocket_net.py --cv data/pocket_clips              # k-fold by clip: prob per candidate
    python src/training/train_pocket_net.py --train data/pocket_clips --save models/pocket_net.pt
    python src/training/train_pocket_net.py --predict data/pocket_clips_test --load models/pocket_net.pt

Each clip's .npz gets "prob" (cross-validated with --cv, from the saved model with --predict), which
offline/learn_pots.py --probs reads to pick the pots and score them.
The frames go in as one stack (frames x RGB channels) with their differences from the first (the ball dropping
out of sight); the features, standardized, join after the convolutions.
"""
import argparse
import glob
import os

import numpy as np
import torch
from torch import nn

EPOCHS = 25
BATCH = 64
FOLDS = 4


class Net(nn.Module):
    def __init__(self, frames: int, features: int) -> None:
        super().__init__()
        c = frames * 3 * 2
        self.conv = nn.Sequential(
            nn.Conv2d(c, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Linear(128 + features, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x, f):
        return self.head(torch.cat([self.conv(x).flatten(1), f], 1)).squeeze(1)


def prepare(X: np.ndarray) -> torch.Tensor:
    """(n, frames, H, W, 3) uint8 -> (n, frames*6, H, W): the frames and their differences from the first."""
    x = torch.from_numpy(X).float().div(255).permute(0, 1, 4, 2, 3)  # n, t, 3, H, W
    d = x - x[:, :1]
    return torch.cat([x, d], 2).flatten(1, 2)


def load(paths: list) -> list:
    return [dict(np.load(p), path=p) for p in paths]


def fit(clips: list, device: str, seed: int = 0):
    torch.manual_seed(seed)
    X = np.concatenate([c["X"] for c in clips])
    F = np.concatenate([c["F"] for c in clips])
    y = np.concatenate([c["y"] for c in clips]).astype(np.float32)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    net = Net(X.shape[1], F.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * ((len(y) + BATCH - 1) // BATCH))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - y.sum()) / max(1, y.sum()), device=device))
    Ft = torch.from_numpy((F - mu) / sd).float()
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(y)).split(BATCH):
            xb = prepare(X[idx.numpy()])
            if torch.rand(1) < 0.5:
                xb = xb.flip(3)
            if torch.rand(1) < 0.5:
                xb = xb.flip(2)
            xb = xb * (0.8 + 0.4 * torch.rand(len(idx), 1, 1, 1))
            loss = loss_fn(net(xb.to(device), Ft[idx].to(device)), torch.from_numpy(y[idx.numpy()]).to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net, mu, sd


@torch.no_grad()
def predict(model, clip: dict, device: str) -> np.ndarray:
    net, mu, sd = model
    net.eval()
    Ft = torch.from_numpy((clip["F"] - mu) / sd).float()
    out = []
    for idx in torch.arange(len(clip["y"])).split(256):
        out.append(torch.sigmoid(net(prepare(clip["X"][idx.numpy()]).to(device), Ft[idx].to(device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def save_prob(clip: dict, prob: np.ndarray) -> None:
    data = {k: v for k, v in clip.items() if k != "path"}
    data["prob"] = prob
    np.savez_compressed(clip["path"], **data)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--cv")
    a.add_argument("--train")
    a.add_argument("--save")
    a.add_argument("--predict")
    a.add_argument("--load")
    args = a.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.cv:
        clips = load(sorted(glob.glob(os.path.join(args.cv, "*.npz"))))
        folds = [clips[k::FOLDS] for k in range(FOLDS)]
        for k, held in enumerate(folds):
            model = fit([c for j, f in enumerate(folds) if j != k for c in f], device)
            for c in held:
                p = predict(model, c, device)
                save_prob(c, p)
                print(os.path.basename(c["path"]), "candidates", len(p), "positive", int(c["y"].sum()),
                      "auc-ish: mean prob pos %.2f neg %.2f" % (p[c["y"] == 1].mean() if c["y"].any() else -1,
                                                                 p[c["y"] == 0].mean() if (c["y"] == 0).any() else -1))
    if args.train:
        model = fit(load(sorted(glob.glob(os.path.join(args.train, "*.npz")))), device)
        torch.save({"state": model[0].state_dict(), "mu": model[1], "sd": model[2],
                    "frames": None}, args.save)
        print("saved", args.save)
    if args.predict:
        ck = torch.load(args.load, weights_only=False)
        clips = load(sorted(glob.glob(os.path.join(args.predict, "*.npz"))))
        net = Net(clips[0]["X"].shape[1], clips[0]["F"].shape[1]).to(device)
        net.load_state_dict(ck["state"])
        for c in clips:
            save_prob(c, predict((net, ck["mu"], ck["sd"]), c, device))
            print("predicted", os.path.basename(c["path"]))


if __name__ == "__main__":
    main()
