"""D. Retinal vessel segmentation on FIVES with a U-Net (ResNet-34 encoder). See PROTOCOL.md.

Usage: python vessels.py --root <extracted FIVES dir> --out <dir>
"""
import argparse, json, math, re, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

SIZE, CROP = 1024, 512
GROUP = {"A": "AMD", "D": "diabetic retinopathy", "G": "glaucoma", "N": "normal"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def find_pairs(root, split):
    sd = [p for p in Path(root).rglob("*") if p.is_dir() and p.name.lower() == split]
    assert sd, f"no {split} dir under {root}"
    sd = sd[0]
    imgs = {p.name: p for p in sd.rglob("*.png") if "original" in str(p.parent).lower()}
    gts = {p.name: p for p in sd.rglob("*.png") if "ground" in str(p.parent).lower()}
    names = sorted(set(imgs) & set(gts), key=lambda n: int(re.match(r"\d+", n).group()))
    ok = []
    for n in names:
        try:
            Image.open(imgs[n]).convert("RGB"); Image.open(gts[n]).convert("L"); ok.append(n)
        except Exception as e:  # truncated archive member
            print(f"skipping unreadable {split}/{n}: {e}", flush=True)
    names = ok
    return [(imgs[n], gts[n], GROUP.get(re.search(r"_([ADGN])", n).group(1), "?")) for n in names]


def load(pairs, size):
    X = np.stack([np.asarray(Image.open(i).convert("RGB").resize((size, size), Image.BILINEAR)) for i, _, _ in pairs])
    Y = np.stack([(np.asarray(Image.open(g).convert("L").resize((size, size), Image.NEAREST)) > 127) for _, g, _ in pairs])
    return X, Y.astype(np.uint8)


def norm(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x, y, dev):
    """x: B,3,H,W float; y: B,1,H,W float. Random crop, flips, rotation."""
    B, _, H, W = x.shape
    i = np.random.randint(0, H - CROP + 1, B); j = np.random.randint(0, W - CROP + 1, B)
    x = torch.stack([x[b, :, i[b]:i[b] + CROP, j[b]:j[b] + CROP] for b in range(B)])
    y = torch.stack([y[b, :, i[b]:i[b] + CROP, j[b]:j[b] + CROP] for b in range(B)])
    ang = torch.empty(B, device=dev).uniform_(-15, 15) * math.pi / 180
    fx = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    fy = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = torch.cos(ang) * fx; th[:, 0, 1] = -torch.sin(ang) * fy  # rotation @ diag(fx, fy)
    th[:, 1, 0] = torch.sin(ang) * fx; th[:, 1, 1] = torch.cos(ang) * fy
    g = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x, g, align_corners=False), (F.grid_sample(y, g, mode="nearest", align_corners=False))


def dice_loss(logit, y, eps=1.0):
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def predict(model, X, dev):
    model.eval(); out = []
    for k in range(len(X)):
        x = torch.from_numpy(X[k:k + 1]).to(dev).float().div(255).permute(0, 3, 1, 2)
        out.append(torch.sigmoid(model(norm(x))).squeeze().float().cpu().numpy())
    return np.stack(out)


def scores(prob, gt):
    """Pixel metrics at threshold 0.5. prob: vessel probabilities in [0, 1]; gt: binary mask, same shape.

    >>> m = np.zeros((4, 4)); m[1:3, 1] = 1
    >>> s = scores(m, m.astype(np.uint8)); float(s["dice"]), float(s["specificity"])
    (1.0, 1.0)
    """
    assert prob.shape == gt.shape, f"shape mismatch {prob.shape} vs {gt.shape}"
    assert prob.min() >= 0 and prob.max() <= 1, "prob must be in [0, 1]"
    assert set(np.unique(gt)) <= {0, 1, True, False}, "gt must be binary"
    pred = prob >= 0.5; g = gt.astype(bool)
    tp = (pred & g).sum(); fp = (pred & ~g).sum(); fn = (~pred & g).sum(); tn = (~pred & ~g).sum()
    sub = np.random.default_rng(0).choice(prob.size, min(prob.size, 200000), replace=False)  # pixel subsample for AUROC
    return dict(dice=2 * tp / (2 * tp + fp + fn), sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                accuracy=(tp + tn) / prob.size, auroc=roc_auc_score(g.ravel()[sub], prob.ravel()[sub]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    import segmentation_models_pytorch as smp
    torch.manual_seed(42); np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr, te = find_pairs(a.root, "train"), find_pairs(a.root, "test")
    print(f"pairs: train {len(tr)} test {len(te)}", flush=True)
    rng = np.random.default_rng(42); vidx = set(rng.choice(len(tr), 60, replace=False).tolist())
    va = [p for k, p in enumerate(tr) if k in vidx]; tr = [p for k, p in enumerate(tr) if k not in vidx]
    t0 = time.time()
    Xtr, Ytr = load(tr, SIZE); Xva, Yva = load(va, SIZE)
    print(f"loaded train {Xtr.shape} val {Xva.shape} in {time.time()-t0:.0f}s; vessel fraction {Ytr.mean():.3f}", flush=True)
    model = smp.Unet("resnet34", encoder_weights="imagenet", classes=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    spe = math.ceil(len(Xtr) / a.bs); total = spe * a.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    best, log = (-1, None), []
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(len(Xtr))
        for i in range(spe):
            idx = np.sort(perm[i * a.bs:(i + 1) * a.bs])
            x = torch.from_numpy(Xtr[idx]).to(dev).float().div(255).permute(0, 3, 1, 2)
            y = torch.from_numpy(Ytr[idx]).to(dev).float().unsqueeze(1)
            x, y = augment(x, y, dev)
            logit = model(norm(x))
            loss = dice_loss(logit, y) + F.binary_cross_entropy_with_logits(logit, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        pv = predict(model, Xva, dev)
        d = float(np.mean([scores(pv[k], Yva[k])["dice"] for k in range(len(Yva))]))
        log.append(dict(epoch=ep + 1, val_dice=d, loss=float(loss), minutes=(time.time() - t0) / 60))
        print(f"epoch {ep+1}: val Dice {d:.4f} loss {loss.item():.3f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        if d > best[0]:
            best = (d, ep + 1); torch.save(model.state_dict(), out / "vessels_unet_best.pt")
    model.load_state_dict(torch.load(out / "vessels_unet_best.pt", map_location=dev))
    del Xtr, Ytr
    per = []
    for k, (ip, gp, grp) in enumerate(te):
        x = np.asarray(Image.open(ip).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))[None]
        prob = predict(model, x, dev)[0]
        gt = np.asarray(Image.open(gp).convert("L")) > 127
        prob = np.asarray(Image.fromarray((prob * 255).astype(np.uint8)).resize(gt.shape[::-1], Image.BILINEAR)) / 255.0
        s = scores(prob, gt); s.update(image=ip.name, group=grp); per.append(s)
        if k < 4:
            Image.fromarray(np.concatenate([np.asarray(Image.open(ip).convert("L").resize((512, 512))),
                                            (np.asarray(Image.fromarray(gt.astype(np.uint8) * 255).resize((512, 512)))),
                                            (np.asarray(Image.fromarray((prob >= 0.5).astype(np.uint8) * 255).resize((512, 512))))], 1)
                            ).save(out / f"example_{k}_{grp.replace(' ', '_')}.png")
    rng = np.random.default_rng(42)
    keys = ["dice", "sensitivity", "specificity", "accuracy", "auroc"]
    summ = {}
    for kname in keys:
        v = np.array([s[kname] for s in per])
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        summ[kname] = dict(mean=float(v.mean()), ci95=list(np.percentile(bs, [2.5, 97.5])))
    by_group = {g: {kname: float(np.mean([s[kname] for s in per if s["group"] == g])) for kname in keys} | {"n": sum(s["group"] == g for s in per)}
                for g in sorted({s["group"] for s in per})}
    res = dict(selected_epoch=best[1], val_log=log, n_test=len(per), overall=summ, by_group=by_group,
               gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None, torch=torch.__version__,
               per_image=[{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in s.items()} for s in per])
    json.dump(res, open(out / "vessels_results.json", "w"), indent=2, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("val_log", "per_image")}, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
