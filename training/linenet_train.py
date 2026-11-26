"""
Trénink LineNet (ResNet18): poloha čáry v pásech + jestli tam čára je + překážka.

Používá ho trainer.py – samostatně se nespouští. Běží na CUDA (PC s RTX), MPS (Mac M1)
nebo CPU. Výsledek je ONNX (opset 11, IR 6), který umí TensorRT 7.1 na Jetsonu Nano.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
import linenet_spec as spec  # noqa: E402

N = spec.N
VAL_FRACTION = 0.15
CHUNK_S = 10.0  # snímky z jedněch 10 s jízdy jsou si podobné → do validace jdou celé bloky


class Cancelled(Exception):
    pass


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_label(dev):
    import platform
    if dev.type == "cuda":
        return "{} (CUDA)".format(torch.cuda.get_device_name(0))
    if dev.type == "mps":
        cpu = ""
        try:
            import subprocess
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
        except Exception:  # noqa: BLE001
            pass
        return "{} (MPS)".format(cpu or "Mac")
    return "{} (CPU)".format(platform.processor() or platform.machine())


# --- model -----------------------------------------------------------------------

def build_backbone(pretrained=True):
    import torchvision
    try:
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        model = torchvision.models.resnet18(weights=weights)
    except AttributeError:  # starší torchvision
        model = torchvision.models.resnet18(pretrained=pretrained)
    model.fc = nn.Linear(512, spec.OUT_SIZE)  # N× x, N× logit čáry, 1× logit překážky
    return model


class Deployed(nn.Module):
    """To, co jde na Jetson: normalizace uvnitř, na výstupu už pravděpodobnosti."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(spec.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(spec.STD).view(1, 3, 1, 1))

    def forward(self, x):
        out = self.net((x - self.mean) / self.std)
        return torch.cat([out[:, :N], torch.sigmoid(out[:, N:])], 1)


# --- data ------------------------------------------------------------------------

def load_dataset(index, img_dir, include_unchecked, progress):
    """→ dict s poli (uint8 výřezy, popisky) a seznamem vzorků; test podlahy jen zkontrolované."""
    roles = {f["id"]: f for f in index["floors"]}
    rows = []
    for s in index["samples"]:
        floor = roles.get(s["floor"])
        if floor is None:
            continue
        if not s.get("checked") and (floor["role"] == "test" or not include_unchecked):
            continue
        rows.append(s)
    imgs, keep = [], []
    t_last = 0
    for i, s in enumerate(rows):
        frame = cv2.imread(str(Path(img_dir) / (s["name"] + ".jpg")))
        if frame is not None:
            imgs.append(spec.crop(frame))
            keep.append(s)
        if time.time() - t_last > 1:
            t_last = time.time()
            progress("prepare", i / max(1, len(rows)), "Načítám snímky {}/{}".format(i, len(rows)))
    if not keep:
        raise ValueError("Žádné použitelné snímky (zkontroluj je v Labelování nebo zaškrtni „použít i nezkontrolované“).")
    xs = np.array([[0.0 if x is None else x for x in s["xs"]] for s in keep], np.float32)
    present = np.array([[0.0 if x is None else 1.0 for x in s["xs"]] for s in keep], np.float32)
    blocked = np.array([1.0 if s.get("blocked") else 0.0 for s in keep], np.float32)
    return {"imgs": np.stack(imgs), "xs": xs, "present": present, "blocked": blocked,
            "samples": keep, "floors": roles}


def split(data, seed=0):
    """train / val (bloky z trénovacích podlah) / test (testovací podlahy)."""
    rng = random.Random(seed)
    chunks = {}
    test = []
    for i, s in enumerate(data["samples"]):
        if data["floors"][s["floor"]]["role"] == "test":
            test.append(i)
        else:
            chunks.setdefault((s["floor"], int(s["t"] // CHUNK_S)), []).append(i)
    keys = sorted(chunks)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * VAL_FRACTION))) if len(keys) > 1 else 0
    val = [i for k in keys[:n_val] for i in chunks[k]]
    train = [i for k in keys[n_val:] for i in chunks[k]]
    return train, val, test


def augment(x, tx):
    """Augmentace na GPU – hlavně barvy a světlo, aby síť nebyla závislá na podlaze.
    x: B×3×H×W float 0–255, tx: B×N polohy (při zrcadlení se otočí znaménko)."""
    b, dev = x.shape[0], x.device
    u = lambda *shape: torch.rand(*shape, device=dev)  # noqa: E731
    flip = u(b) < 0.5  # zrcadlení: čára vlevo ↔ vpravo
    x = torch.where(flip.view(b, 1, 1, 1), x.flip(3), x)
    tx = torch.where(flip.view(b, 1), -tx, tx)
    perm = u(b) < 0.3  # prohození barevných kanálů = úplně jiná barva podlahy
    if perm.any():
        idx = torch.stack([torch.randperm(3, device=dev) for _ in range(b)])
        x = torch.where(perm.view(b, 1, 1, 1), torch.gather(x, 1, idx.view(b, 3, 1, 1).expand_as(x)), x)
    gray = u(b) < 0.15
    x = torch.where(gray.view(b, 1, 1, 1), x.mean(1, keepdim=True).expand_as(x), x)
    x = x * (0.55 + 0.9 * u(b, 1, 1, 1)) + (u(b, 1, 1, 1) - 0.5) * 70  # jas, kontrast
    x = x * (0.85 + 0.3 * u(b, 3, 1, 1))  # barevný nádech
    # stín: tmavší obdélník přes část obrazu
    h, w = x.shape[2], x.shape[3]
    sh = u(b) < 0.35
    if sh.any():
        x0, x1 = (u(b) * w).long(), (u(b) * w).long()
        lo, hi = torch.min(x0, x1), torch.max(x0, x1) + w // 6
        cols = torch.arange(w, device=dev).view(1, w)
        m = ((cols >= lo.view(b, 1)) & (cols < hi.view(b, 1)) & sh.view(b, 1)).float()
        x = x * (1 - m.view(b, 1, 1, w) * (0.25 + 0.35 * u(b, 1, 1, 1)))
    blur = u(b) < 0.2
    if blur.any():
        x = torch.where(blur.view(b, 1, 1, 1), F.avg_pool2d(x, 3, 1, 1, count_include_pad=False), x)
    x = x + torch.randn_like(x) * (u(b, 1, 1, 1) * 8)
    return x.clamp(0, 255), tx


def loss_fn(out, tx, tp, tb, pos_weight):
    px, pp, pb = out[:, :N], out[:, N:2 * N], out[:, 2 * N]
    lx = (F.smooth_l1_loss(px, tx, reduction="none", beta=0.1) * tp).sum() / tp.sum().clamp(min=1)
    lp = F.binary_cross_entropy_with_logits(pp, tp)
    lb = F.binary_cross_entropy_with_logits(pb, tb, pos_weight=pos_weight)
    return 4 * lx + 0.5 * lp + 0.5 * lb


def predict(net, data, idx, dev, batch=128):
    """→ (x N, pravděpodobnost čáry N, pravděpodobnost překážky) pro vybrané indexy."""
    net.eval()
    mean = torch.tensor(spec.MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(spec.STD, device=dev).view(1, 3, 1, 1)
    outs = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            bi = idx[i:i + batch]
            x = torch.from_numpy(data["imgs"][bi]).to(dev).permute(0, 3, 1, 2).float()
            outs.append(net((x - mean) / std).float().cpu())
    if not outs:
        return np.zeros((0, N)), np.zeros((0, N)), np.zeros(0)
    out = torch.cat(outs)
    return out[:, :N].numpy(), torch.sigmoid(out[:, N:2 * N]).numpy(), torch.sigmoid(out[:, 2 * N]).numpy()


def line_metrics(pred_x, pred_present, label_x, label_present):
    """MAE polohy (jen pásy, kde čára je a metoda ji našla) + přesnost určení, jestli tam čára je."""
    both = (label_present > 0.5) & pred_present
    mae = float(np.abs(pred_x - label_x)[both].mean()) if both.any() else None
    acc = float((pred_present == (label_present > 0.5)).mean()) if label_present.size else None
    return mae, acc


def blocked_metrics(p, y):
    if len(y) == 0:
        return {}
    pred = p > 0.5
    y = y > 0.5
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if tp + fn else None)
    return {"accuracy": float((pred == y).mean()), "precision": prec, "recall": rec, "f1": f1,
            "positives": int(y.sum()), "n": int(len(y))}


def evaluate(net, data, val, test, dev):
    """Metriky po podlahách: AI vs. kontrast (CV) na zkontrolovaných snímcích."""
    rows = []
    all_p, all_y = [], []
    for split_name, idx_all in (("validace", val), ("test", test)):
        by_floor = {}
        for i in idx_all:
            by_floor.setdefault(data["samples"][i]["floor"], []).append(i)
        for fid, idx in sorted(by_floor.items()):
            px, pp, pb = predict(net, data, idx, dev)
            all_p.append(pb)
            all_y.append(data["blocked"][idx])
            chk = np.array([bool(data["samples"][i].get("checked")) for i in idx])
            if not chk.any():
                continue
            ci = [i for i, c in zip(idx, chk) if c]
            lx, lp = data["xs"][ci], data["present"][ci]
            ai_mae, ai_acc = line_metrics(px[chk], pp[chk] > 0.5, lx, lp)
            cv = [data["samples"][i].get("cv_xs") or [None] * N for i in ci]
            cv_x = np.array([[0.0 if v is None else v for v in c] for c in cv], np.float32)
            cv_p = np.array([[v is not None for v in c] for c in cv])
            cv_mae, cv_acc = line_metrics(cv_x, cv_p, lx, lp)
            bm = blocked_metrics(pb[chk], data["blocked"][ci])
            rows.append({"floor": fid, "name": data["floors"][fid]["name"], "split": split_name, "n": len(ci),
                         "ai_mae": ai_mae, "cv_mae": cv_mae, "ai_presence_acc": ai_acc, "cv_presence_acc": cv_acc,
                         "blocked_f1": bm.get("f1"), "blocked_n": bm.get("positives")})
    blocked = blocked_metrics(np.concatenate(all_p) if all_p else np.zeros(0),
                              np.concatenate(all_y) if all_y else np.zeros(0))

    def mean_of(split_name, key):
        vals = [(r[key], r["n"]) for r in rows if r["split"] == split_name and r[key] is not None]
        return sum(v * n for v, n in vals) / sum(n for _, n in vals) if vals else None
    summary = {"val_mae": mean_of("validace", "ai_mae"), "test_mae": mean_of("test", "ai_mae"),
               "val_cv_mae": mean_of("validace", "cv_mae"), "test_cv_mae": mean_of("test", "cv_mae"),
               "test_presence_acc": mean_of("test", "ai_presence_acc"), "blocked_f1": blocked.get("f1")}
    return {"per_floor": rows, "blocked": blocked, "summary": summary}


# --- trénink -----------------------------------------------------------------------

def train(data, epochs, progress, device=None, batch=64, lr=1e-3, seed=0):
    """Natrénuje síť. progress(phase, frac, msg, **extra) hlásí průběh (a může vyhodit Cancelled).
    Vrací (net, history, metrics)."""
    torch.manual_seed(seed)
    random.seed(seed)
    dev = pick_device(device)
    train_idx, val_idx, test_idx = split(data, seed)
    if len(train_idx) < 20:
        raise ValueError("Málo trénovacích snímků ({}).".format(len(train_idx)))
    net = build_backbone(pretrained=True).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(train_idx) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    mean = torch.tensor(spec.MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(spec.STD, device=dev).view(1, 3, 1, 1)
    n_pos = float(data["blocked"][train_idx].sum())
    pos_weight = torch.tensor(min(10.0, (len(train_idx) - n_pos) / max(n_pos, 1.0)), device=dev)

    imgs = torch.from_numpy(data["imgs"])
    txs, tps, tbs = (torch.from_numpy(data[k]) for k in ("xs", "present", "blocked"))

    def batch_tensors(bi, aug):
        x = imgs[bi].to(dev).permute(0, 3, 1, 2).float()
        tx, tp, tb = txs[bi].to(dev), tps[bi].to(dev), tbs[bi].to(dev)
        if aug:
            x, tx = augment(x, tx)
        return (x - mean) / std, tx, tp, tb

    history, best, best_state = [], None, None
    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        random.shuffle(train_idx)
        tot, cnt = 0.0, 0
        for i in range(0, len(train_idx), batch):
            bi = train_idx[i:i + batch]
            x, tx, tp, tb = batch_tensors(bi, True)
            loss = loss_fn(net(x), tx, tp, tb, pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(bi)
            cnt += len(bi)
        rec = {"epoch": epoch + 1, "train_loss": tot / cnt}
        if val_idx:
            net.eval()
            vl, vn = 0.0, 0
            with torch.no_grad():
                for i in range(0, len(val_idx), 128):
                    bi = val_idx[i:i + 128]
                    x, tx, tp, tb = batch_tensors(bi, False)
                    vl += loss_fn(net(x), tx, tp, tb, pos_weight).item() * len(bi)
                    vn += len(bi)
            px, pp, pb = predict(net, data, val_idx, dev)
            mae, _ = line_metrics(px, np.ones_like(pp, bool), data["xs"][val_idx], data["present"][val_idx])
            rec.update(val_loss=vl / vn, val_mae=mae,
                       val_blocked_acc=float(((pb > 0.5) == (data["blocked"][val_idx] > 0.5)).mean()))
        score = rec.get("val_loss", rec["train_loss"])
        if best is None or score < best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        history.append({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()})
        el = time.time() - t0
        eta = el / (epoch + 1) * (epochs - epoch - 1)
        msg = "Epocha {}/{} · loss {:.4f}".format(epoch + 1, epochs, rec["train_loss"])
        if rec.get("val_mae") is not None:
            msg += " · chyba polohy na validaci {:.3f}".format(rec["val_mae"])
        progress("train", (epoch + 1) / epochs, msg, history=history, eta_s=eta)

    net.load_state_dict(best_state)
    progress("eval", 0, "Vyhodnocuji na validačních a testovacích podlahách…")
    metrics = evaluate(net, data, val_idx, test_idx, dev)
    metrics.update(n_train=len(train_idx), n_val=len(val_idx), n_test=len(test_idx), device=device_label(dev),
                   train_time_s=round(time.time() - t0), epochs=epochs)
    return net.cpu().eval(), history, metrics


def export_onnx(net, path):
    """ONNX pro TensorRT 7.1 (Jetson Nano, JetPack 4.5): opset 11, IR verze 6, pevný tvar 1×3×H×W."""
    import onnx
    model = Deployed(net).eval()
    dummy = torch.zeros(1, 3, spec.IN_H, spec.IN_W)
    kw = dict(input_names=[spec.INPUT_NAME], output_names=[spec.OUTPUT_NAME], opset_version=11, do_constant_folding=True)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
    except TypeError:  # starší PyTorch nemá parametr dynamo
        torch.onnx.export(model, dummy, str(path), **kw)
    m = onnx.load(str(path))
    m.ir_version = 6  # parser v TensorRT 7.1 novější IR odmítne
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    # kontrola: stejný výsledek jako PyTorch
    with torch.no_grad():
        ref = model(dummy + 128).numpy()
    try:
        import onnxruntime as ort
        out = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
            None, {spec.INPUT_NAME: (dummy + 128).numpy()})[0]
        if not np.allclose(out, ref, atol=1e-3):
            raise RuntimeError("ONNX dává jiné výsledky než PyTorch")
    except ImportError:
        pass
    return os.path.getsize(path)


def save_report(run_dir, history, metrics):
    """Grafy a metriky do runs/<úloha>/ – podklady pro prezentaci."""
    run_dir = Path(run_dir)
    (run_dir / "metrics.json").write_text(json.dumps({"history": history, "metrics": metrics}, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    blue, orange = "#2a78d6", "#eb6834"
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=150)
    ax.plot(ep, [h["train_loss"] for h in history], color=blue, lw=2, label="trénink")
    if history and "val_loss" in history[0]:
        ax.plot(ep, [h["val_loss"] for h in history], color=orange, lw=2, label="validace")
    ax.set_xlabel("epocha")
    ax.set_ylabel("loss")
    ax.set_title("LineNet – průběh tréninku")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(run_dir / "loss.png")
    plt.close(fig)
    rows = [r for r in metrics["per_floor"] if r["ai_mae"] is not None]
    if rows:
        fig, ax = plt.subplots(figsize=(6, 3.4), dpi=150)
        xi = np.arange(len(rows))
        ax.bar(xi - 0.2, [r["ai_mae"] for r in rows], 0.38, color=blue, label="AI (LineNet)")
        ax.bar(xi + 0.2, [r["cv_mae"] or 0 for r in rows], 0.38, color=orange, label="kontrast (CV)")
        ax.set_xticks(xi)
        ax.set_xticklabels([r["name"] + ("\n(test)" if r["split"] == "test" else "") for r in rows], fontsize=8)
        ax.set_ylabel("chyba polohy čáry (MAE)")
        ax.set_title("AI vs. klasické CV po podlahách")
        ax.grid(axis="y", alpha=.25)
        ax.legend(frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(run_dir / "ai_vs_cv.png")
        plt.close(fig)
