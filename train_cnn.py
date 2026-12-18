"""Train the orientation CNN from scratch on calibration takes and test on a held-out take.

    python train_cnn.py --train C1 --test C3
If you only have one take, omit --test: the last 30% of every pose block is held out (weaker test).
"""
import argparse, os, json
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from common import CLASSES
from cnn import OrientNet, to_tensor, augment


def load(root, takes, name="crops.npz", split=False):
    """Returns X, y (and, with split=True, a boolean 'held-out' mask).
    The held-out mask takes the LAST 30% (in time) of every pose segment of every seat in every take, and the 1.5 s
    just before it is dropped from training (mask value -1) so neighbouring frames cannot leak across the split."""
    Xs, ys, ms = [], [], []
    for t in takes:
        d = np.load(os.path.join(root, t, name))
        X, y, seat, tt = d["X"], d["y"], d["seat"], d["t"]
        mask = np.zeros(len(y), int)
        for s in np.unique(seat):
            idx = np.where(seat == s)[0]
            idx = idx[np.argsort(tt[idx])]
            seg_start = 0
            for k in range(1, len(idx) + 1):
                if k == len(idx) or y[idx[k]] != y[idx[seg_start]] or tt[idx[k]] - tt[idx[k - 1]] > 1.5:
                    seg = idx[seg_start:k]
                    cut = tt[seg[0]] + 0.7 * (tt[seg[-1]] - tt[seg[0]])
                    mask[seg[tt[seg] >= cut]] = 1
                    mask[seg[(tt[seg] >= cut - 1.5) & (tt[seg] < cut)]] = -1
                    seg_start = k
        Xs.append(X); ys.append(y); ms.append(mask)
    X, y, m = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ms)
    return (X, y, m) if split else (X, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--root", default="data")
    ap.add_argument("--name", default="crops.npz")
    ap.add_argument("--extra", nargs="*", default=[], help="takes whose weak.npz crops are added to TRAINING only (tuning take)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="results")
    ap.add_argument("--model-out", help="checkpoint path (default: model.pt, or OUT/model.pt for cross-take tests)")
    a = ap.parse_args()
    if set(a.test) & set(a.train + a.extra):
        ap.error("Test takes must be disjoint from training and weak-label takes")
    if a.epochs < 1:
        ap.error("Use at least one training epoch")
    checkpoint = a.model_out or (os.path.join(a.out, "model.pt") if a.test else "model.pt")
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint)), exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    if a.test:
        Xtr, ytr = load(a.root, a.train, a.name)
        Xte, yte = load(a.root, a.test, a.name)
        print("TEST SET = whole other take(s): " + " ".join(a.test) + "  (excluded from training)")
    else:   # weaker test: last 30% of every pose segment (time-split inside the training takes)
        X, y, m = load(a.root, a.train, a.name, split=True)
        Xtr, ytr, Xte, yte = X[m == 0], y[m == 0], X[m == 1], y[m == 1]
        print("TEST SET = last 30% in time of every pose segment (same people/seats, unseen moments)")
    for tk in a.extra:
        d = np.load(os.path.join(a.root, tk, "weak.npz"))
        Xtr, ytr = np.concatenate([Xtr, d["X"]]), np.concatenate([ytr, d["y"]])
        print(f"added {len(d['y'])} weak exam crops from {tk} to training:", np.bincount(d['y'], minlength=5).tolist())
    # validation = 10% of train (random), used to pick the best epoch
    idx = np.random.permutation(len(Xtr)); nv = max(1, len(idx) // 10)
    Xva, yva, Xtr, ytr = Xtr[idx[:nv]], ytr[idx[:nv]], Xtr[idx[nv:]], ytr[idx[nv:]]
    print(f"train {len(Xtr)}  val {len(Xva)}  test {len(Xte)}")
    cnt = np.bincount(ytr, minlength=5).astype(np.float32)
    w = torch.tensor(cnt.sum() / (5 * np.maximum(cnt, 1)))          # class balancing
    net = OrientNet(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xt, yt, Xv, Xe = to_tensor(Xtr), torch.from_numpy(ytr).long(), to_tensor(Xva), to_tensor(Xte)
    g = torch.Generator().manual_seed(0)
    best, best_state = -1, None
    for ep in range(a.epochs):
        net.train(); perm = torch.randperm(len(Xt), generator=g); tot = 0
        for i in range(0, len(Xt), 64):
            b = perm[i:i + 64]
            xb, yb = augment(Xt[b], yt[b], g)
            opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sched.step(); net.eval()
        with torch.no_grad():
            va = (net(Xv).argmax(1).numpy() == yva).mean()
        print(f"epoch {ep+1:2d} loss {tot/len(Xt):.3f} val acc {va:.3f}")
        if va >= best:
            best, best_state = va, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        pred = net(Xe).argmax(1).numpy()
    acc = float((pred == yte).mean())
    cm = confusion_matrix(yte, pred, labels=range(5))
    rep = classification_report(yte, pred, labels=range(5), target_names=CLASSES, zero_division=0)
    print("TEST accuracy", acc); print(rep)
    torch.save(net.state_dict(), checkpoint)
    print("Checkpoint:", checkpoint)
    split = "whole take" if a.test else "within take, last 30% of each segment"
    open(os.path.join(a.out, "cnn_report.txt"), "w").write(f"{split} | train {a.train} | extra {a.extra} | test {a.test or a.train}\ntest accuracy {acc:.4f}\n\n{rep}\nconfusion matrix (rows=true)\n{cm}\n")
    json.dump({"split": split, "train": a.train, "extra": a.extra, "test": a.test or a.train, "test_acc": acc, "val_acc": float(best), "n_train": len(Xtr), "n_test": len(Xte)}, open(os.path.join(a.out, "cnn_summary.json"), "w"))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(5)); ax.set_xticklabels(CLASSES, rotation=45); ax.set_yticks(range(5)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"CNN confusion matrix (test acc {acc:.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "cnn_confusion.png"), dpi=150)


if __name__ == "__main__":
    main()
