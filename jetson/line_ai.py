#!/usr/bin/env python3
"""
AI rozpoznávání čáry: ResNet18, který pro každý pás z line_follower.BANDS
předpovídá, kde v něm je čára (x -1..1) a jestli tam vůbec je.

Data:     ~/line_data/images/<jméno>.jpg + <jméno>.json  {"xs": [x nebo null] * 5}
Trénování: python3 line_ai.py train   (spouští ho i stránka /data)
Model:    ~/line_model.pth (PyTorch) a ~/line_model_trt.pth (TensorRT pro jízdu)
"""
import glob
import json
import os
import random
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from line_follower import BANDS

DATA_DIR = os.path.expanduser("~/line_data")
IMG_DIR = os.path.join(DATA_DIR, "images")
STATUS_FILE = os.path.join(DATA_DIR, "train_status.json")
MODEL_FILE = os.path.expanduser("~/line_model.pth")
TRT_FILE = os.path.expanduser("~/line_model_trt.pth")

IN_W, IN_H = 256, 96  # vstup sítě: výřez oblasti hledání čáry
N = len(BANDS)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def crop(frame):
    """Výřez oblasti hledání (stejná jako u detekce podle kontrastu) → IN_W×IN_H RGB."""
    h = frame.shape[0]
    roi = frame[int(BANDS[0][0] * h):int(BANDS[-1][1] * h)]
    roi = cv2.resize(roi, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)


# --- data -------------------------------------------------------------------

def save_sample(frame, xs):
    os.makedirs(IMG_DIR, exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S-") + "%03d" % (int(time.time() * 1000) % 1000)
    cv2.imwrite(os.path.join(IMG_DIR, name + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    write_label(name, xs, checked=False)
    return name


def write_label(name, xs, checked):
    with open(os.path.join(IMG_DIR, name + ".json"), "w") as f:
        json.dump({"xs": [None if x is None else round(float(x), 4) for x in xs], "checked": checked}, f)


def read_label(name):
    with open(os.path.join(IMG_DIR, name + ".json")) as f:
        return json.load(f)


def list_samples():
    names = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(IMG_DIR, "*.json")))
    out = []
    for n in names:
        try:
            lab = read_label(n)
        except (OSError, ValueError):
            continue
        out.append({"name": n, "xs": lab["xs"], "checked": lab.get("checked", False)})
    return out


def delete_sample(name):
    for ext in (".jpg", ".json"):
        try:
            os.remove(os.path.join(IMG_DIR, name + ext))
        except OSError:
            pass


# --- model ------------------------------------------------------------------

def build_model(pretrained):
    import torch
    import torchvision
    model = torchvision.models.resnet18(pretrained=pretrained)
    model.fc = torch.nn.Linear(512, 2 * N)  # N× poloha x + N× „je tam čára“
    return model


def write_status(**kw):
    os.makedirs(DATA_DIR, exist_ok=True)
    kw["time"] = time.time()
    tmp = STATUS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(kw, f)
    os.replace(tmp, STATUS_FILE)


def read_status():
    try:
        with open(STATUS_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"state": "none"}


def train(epochs=15, batch=16, lr=1e-3):
    """Natrénuje model. Po dobu trénování zvedne takty GPU na maximum (v 5W režimu
    jinak GPU běží na 77 MHz, trénování je ~5× pomalejší a padá na časovém limitu GPU)."""
    store = "/tmp/jetson_clocks_orig.conf"
    clocks = ["sudo", "-n", "/usr/bin/jetson_clocks"]
    boosted = (subprocess.call(clocks + ["--store", store]) == 0
               and subprocess.call(clocks) == 0)
    try:
        _train(epochs, batch, lr)
    finally:
        if boosted:
            subprocess.call(clocks + ["--restore", store])


def _train(epochs, batch, lr):
    import torch
    import torch.nn.functional as F
    from torch2trt import torch2trt

    write_status(state="running", msg="Načítám data…", progress=0)
    samples = list_samples()
    if len(samples) < 50:
        write_status(state="error", msg="Málo dat: {} snímků, potřeba aspoň 50.".format(len(samples)))
        return

    imgs, xs, present = [], [], []
    for s in samples:
        frame = cv2.imread(os.path.join(IMG_DIR, s["name"] + ".jpg"))
        if frame is None:
            continue
        imgs.append(crop(frame))
        xs.append([0.0 if x is None else x for x in s["xs"]])
        present.append([0.0 if x is None else 1.0 for x in s["xs"]])
    imgs = torch.from_numpy(np.stack(imgs))                 # n×H×W×3 uint8
    xs = torch.tensor(xs, dtype=torch.float32)
    present = torch.tensor(present, dtype=torch.float32)

    idx = list(range(len(imgs)))
    random.seed(0)
    random.shuffle(idx)
    n_val = max(5, len(idx) // 10)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def prep(batch_imgs, augment):
        x = batch_imgs.to(device).permute(0, 3, 1, 2).float()
        if augment:
            # náhodný jas, kontrast a barevný nádech – odolnost vůči osvětlení
            b = x.shape[0]
            x = x * torch.empty(b, 1, 1, 1, device=device).uniform_(0.6, 1.4)
            x = x + torch.empty(b, 1, 1, 1, device=device).uniform_(-30, 30)
            x = x * torch.empty(b, 3, 1, 1, device=device).uniform_(0.9, 1.1)
            x = x.clamp(0, 255)
        return (x - mean) / std

    model = build_model(pretrained=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def loss_fn(out, tx, tp):
        px, pp = out[:, :N], out[:, N:]
        lx = ((px - tx) ** 2 * tp).sum() / tp.sum().clamp(min=1)
        lp = F.binary_cross_entropy_with_logits(pp, tp)
        return lx + 0.5 * lp, lx

    best = None
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        random.shuffle(train_idx)
        for i in range(0, len(train_idx), batch):
            bi = train_idx[i:i + batch]
            x = prep(imgs[bi], augment=True)
            tx, tp = xs[bi].to(device), present[bi].to(device)
            if random.random() < 0.5:  # zrcadlení: čára vlevo ↔ vpravo
                x = x.flip(3)
                tx = -tx
            # běžná přesnost – smíšená (AMP) v PyTorch 1.6 na Jetsonu Nano padá
            loss, _ = loss_fn(model(x), tx, tp)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            err_sum, cnt = 0.0, 0.0
            for i in range(0, len(val_idx), batch):
                bi = val_idx[i:i + batch]
                out = model(prep(imgs[bi], augment=False)).float()
                tp = present[bi].to(device)
                err_sum += ((out[:, :N] - xs[bi].to(device)).abs() * tp).sum().item()
                cnt += tp.sum().item()
            val_err = err_sum / max(cnt, 1)
        if best is None or val_err < best:
            best = val_err
            torch.save(model.state_dict(), MODEL_FILE)
        elapsed = time.time() - t0
        write_status(state="running", progress=(epoch + 1) / epochs, epoch=epoch + 1, epochs=epochs,
                     val_err=round(val_err, 4), best=round(best, 4), samples=len(imgs),
                     msg="Epocha {}/{} – chyba {:.3f} (nejlepší {:.3f}), zbývá ~{:.0f} min".format(
                         epoch + 1, epochs, val_err, best, elapsed / (epoch + 1) * (epochs - epoch - 1) / 60))

    write_status(state="running", progress=1, msg="Převádím model do TensorRT (asi minutu)…", best=round(best, 4))
    model.load_state_dict(torch.load(MODEL_FILE))
    model = model.eval().half()
    trt = torch2trt(model, [torch.zeros(1, 3, IN_H, IN_W, device=device).half()], fp16_mode=True)
    torch.save(trt.state_dict(), TRT_FILE)
    write_status(state="done", progress=1, samples=len(imgs), best=round(best, 4),
                 msg="Hotovo – {} snímků, průměrná chyba {:.3f} (0.05 = 2,5 % šířky obrazu).".format(len(imgs), best))


# --- jízda ------------------------------------------------------------------

class AIDetector:
    """Načte TensorRT model na pozadí a pak vrací polohy čáry v pásech."""

    def __init__(self):
        self.model = None
        self.loaded_mtime = None
        self.loading = False
        self.error = None
        self.lock = threading.Lock()

    def available(self):
        return os.path.exists(TRT_FILE)

    def ensure_loaded(self):
        """Spustí (pře)načtení, když model ještě není načtený nebo se na disku změnil."""
        if not self.available() or self.loading:
            return
        mtime = os.path.getmtime(TRT_FILE)
        if mtime == self.loaded_mtime:
            return
        self.loading = True
        threading.Thread(target=self._load, args=(mtime,), daemon=True).start()

    def _load(self, mtime):
        try:
            import torch
            from torch2trt import TRTModule
            m = TRTModule()
            m.load_state_dict(torch.load(TRT_FILE))
            self.mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1).half()
            self.std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1).half()
            self.torch = torch
            with self.lock:
                self.model = m
                self.loaded_mtime = mtime
                self.error = None
            print("AI model načten.", flush=True)
        except Exception as e:  # noqa: BLE001 – chybu ukážeme na stránce
            self.error = "AI model se nepodařilo načíst: {}".format(e)
            print(self.error, flush=True)
        finally:
            self.loading = False

    def ready(self):
        return self.model is not None

    def predict(self, frame):
        """Vrací seznam N hodnot: x čáry v pásu (-1..1) nebo None, když tam čára není."""
        torch = self.torch
        with self.lock, torch.no_grad():
            x = torch.from_numpy(crop(frame)).cuda().permute(2, 0, 1).unsqueeze(0).half()
            out = self.model((x - self.mean) / self.std).float()[0].cpu().numpy()
        xs = out[:N]
        present = out[N:] > 0  # logit > 0 ⇔ pravděpodobnost > 50 %
        return [float(np.clip(x, -1, 1)) if p else None for x, p in zip(xs, present)]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        # Bez tohoto PyTorch 1.6 na Jetsonu Nano při trénování padá na
        # „CUDA error: the launch timed out“ (hromadění úloh ve frontě GPU).
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
        try:
            train()
        except Exception as e:  # noqa: BLE001
            write_status(state="error", msg="Trénování selhalo: {}".format(e))
            raise
    else:
        print(__doc__)
