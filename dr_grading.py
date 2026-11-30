"""C. Diabetic retinopathy grading on RetinaMNIST (224 px). See PROTOCOL.md.

Usage: python dr_grading.py --model dinov2_vits14|resnet18 --data <retinamnist_224.npz> --out <dir>
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, roc_auc_score, precision_recall_fscore_support

LR = {"dinov2_vits14": 5e-5, "resnet18": 3e-4}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build(name):
    if name == "dinov2_vits14":
        import timm
        return timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=5, img_size=224)
    import torchvision
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 5)
    return m


def to_input(x_uint8, dev, train):
    x = torch.from_numpy(x_uint8).to(dev).float().div_(255).permute(0, 3, 1, 2)  # B,3,H,W
    if train:
        B = x.shape[0]
        s = torch.empty(B, device=dev).uniform_(0.85, 1.0).sqrt()
        ang = torch.empty(B, device=dev).uniform_(-15, 15) * math.pi / 180
        fx = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        fy = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        th = torch.zeros(B, 2, 3, device=dev)
        th[:, 0, 0] = s * torch.cos(ang) * fx; th[:, 0, 1] = -s * torch.sin(ang) * fy  # scale * rotation @ diag(fx, fy)
        th[:, 1, 0] = s * torch.sin(ang) * fx; th[:, 1, 1] = s * torch.cos(ang) * fy
        th[:, :, 2] = (1 - s).unsqueeze(1) * torch.empty(B, 2, device=dev).uniform_(-1, 1)
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)
        b = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.9, 1.1)
        c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.9, 1.1)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (((x - m) * c + m) * b).clamp(0, 1)
    return (x - MEAN.to(dev)) / STD.to(dev)


@torch.no_grad()
def predict(model, X, dev, bs=128):
    model.eval()
    return torch.cat([F.softmax(model(to_input(X[i:i + bs], dev, False)), 1).float().cpu()
                      for i in range(0, len(X), bs)]).numpy()


def qwk(y, pred):
    """Quadratic weighted kappa between true and predicted DR grades.

    >>> float(qwk([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]))
    1.0
    """
    return cohen_kappa_score(y, pred, weights="quadratic")


def evaluate(y, p, B=2000, seed=42):
    """y: (n,) grades 0..4; p: (n, 5) probabilities. Referable DR = grade >= 2."""
    assert p.shape == (len(y), 5), f"p must be (n, 5), got {p.shape}"
    assert set(np.unique(y)) <= set(range(5)), "grades must be 0..4"
    assert np.allclose(p.sum(1), 1, atol=1e-3), "rows of p must be probabilities"
    pred = p.argmax(1)
    rng = np.random.default_rng(seed)
    boots = [qwk(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    _, _, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    yr, pr = (y >= 2).astype(int), (pred >= 2).astype(int)
    prec, rec, f1r, _ = precision_recall_fscore_support(yr, pr, average="binary", zero_division=0)
    return dict(qwk=qwk(y, pred), qwk_ci95=list(np.percentile(boots, [2.5, 97.5])),
                accuracy=float((pred == y).mean()), macro_f1=float(f1),
                referable_auroc=roc_auc_score(yr, p[:, 2:].sum(1)),
                referable_sensitivity=float(pr[yr == 1].mean()), referable_specificity=float(1 - pr[yr == 0].mean()),
                referable_precision=float(prec), referable_f1=float(f1r),
                n_test=int(len(y)), test_grade_counts=np.bincount(y, minlength=5).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(LR))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    torch.manual_seed(42); rng = np.random.default_rng(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = np.load(a.data)
    Xtr, ytr = d["train_images"], d["train_labels"].ravel().astype(np.int64)
    Xva, yva = d["val_images"], d["val_labels"].ravel().astype(np.int64)
    Xte, yte = d["test_images"], d["test_labels"].ravel().astype(np.int64)
    print(f"{a.model} on {dev} ({torch.cuda.get_device_name(0) if dev.type=='cuda' else ''}); train {np.bincount(ytr)} val {np.bincount(yva)} test {np.bincount(yte)}", flush=True)
    cnt = np.bincount(ytr, minlength=5)
    w = torch.tensor(cnt.sum() / (5 * cnt), dtype=torch.float32, device=dev)
    model = build(a.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[a.model], weight_decay=0.05)
    spe = math.ceil(len(ytr) / a.bs); total = spe * a.epochs; warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    best, log, t0 = (-2, None), [], time.time()
    for ep in range(a.epochs):
        model.train(); perm = rng.permutation(len(ytr))
        for i in range(spe):
            idx = np.sort(perm[i * a.bs:(i + 1) * a.bs])
            loss = F.cross_entropy(model(to_input(Xtr[idx], dev, True)), torch.from_numpy(ytr[idx]).to(dev), weight=w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        k = qwk(yva, predict(model, Xva, dev).argmax(1))
        log.append(dict(epoch=ep + 1, val_qwk=k, loss=float(loss), minutes=(time.time() - t0) / 60))
        print(f"epoch {ep+1}: val QWK {k:.4f} loss {loss.item():.3f}", flush=True)
        if k > best[0]:
            best = (k, ep + 1); torch.save(model.state_dict(), out / f"dr_{a.model}_best.pt")
    model.load_state_dict(torch.load(out / f"dr_{a.model}_best.pt", map_location=dev))
    p = predict(model, Xte, dev)
    np.save(out / f"dr_{a.model}_test_probs.npy", p); np.save(out / "dr_test_labels.npy", yte)
    res = dict(model=a.model, selected_epoch=best[1], val_log=log, device=str(dev),
               gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None, torch=torch.__version__,
               **evaluate(yte, p))
    json.dump(res, open(out / f"dr_{a.model}_results.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "val_log"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
