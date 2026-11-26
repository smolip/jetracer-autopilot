"""
Společná specifikace sítě LineNet – používá ji Jetson (sběr dat, inference)
i trénovací skript na PC/Macu. Cokoliv se tu změní, musí se natrénovat znovu.

Vstup sítě:  výřez spodní části obrazu (oblast hledání čáry) zmenšený na IN_W×IN_H,
             RGB, float32 0–255, tvar 1×3×IN_H×IN_W. Normalizace je uvnitř modelu.
Výstup sítě: 1×OUT_SIZE = [x čáry v N pásech (-1..1),
                           pravděpodobnost, že v pásu čára je (N×),
                           pravděpodobnost, že je trasa blokovaná překážkou]

Musí fungovat na Pythonu 3.6 (Jetson) i 3.9+ (PC).
"""
import cv2
import numpy as np

# Pásy, ve kterých se hledá čára: (horní okraj, dolní okraj) jako podíl výšky obrazu, váha.
# Bližší pás (dole) má větší váhu, vzdálenější pomáhá předvídat zatáčku.
BANDS = [(0.35, 0.48, 0.10), (0.48, 0.61, 0.15), (0.61, 0.74, 0.20),
         (0.74, 0.87, 0.25), (0.87, 0.99, 0.30)]
N = len(BANDS)

IN_W, IN_H = 256, 96
OUT_SIZE = 2 * N + 1
MEAN = [0.485 * 255, 0.456 * 255, 0.406 * 255]
STD = [0.229 * 255, 0.224 * 255, 0.225 * 255]
INPUT_NAME = "image"
OUTPUT_NAME = "out"

# Kategorie polohy čáry (pro přehled pokrytí dat): podle váženého průměru pásů.
SIDE_LIMIT = 0.25


def crop(frame_bgr):
    """Snímek z kamery (BGR) → výřez IN_H×IN_W×3 RGB uint8."""
    h = frame_bgr.shape[0]
    roi = frame_bgr[int(BANDS[0][0] * h):int(BANDS[-1][1] * h)]
    roi = cv2.resize(roi, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)


def to_input(frame_bgr):
    """Snímek → vstupní tenzor sítě 1×3×H×W float32 (0–255)."""
    x = crop(frame_bgr).astype(np.float32).transpose(2, 0, 1)
    return np.ascontiguousarray(x[None])


def decode(out):
    """Výstup sítě (OUT_SIZE čísel) → (xs: N× x nebo None, presence: N×p, blocked: p)."""
    out = np.asarray(out, dtype=np.float32).reshape(-1)
    xs = out[:N]
    present = out[N:2 * N]
    return ([float(np.clip(x, -1, 1)) if p > 0.5 else None for x, p in zip(xs, present)],
            [float(p) for p in present], float(out[2 * N]))


def line_error(xs):
    """Vážená odchylka čáry od středu (-1..1) nebo None, když čára není v žádném pásu."""
    total = weighted = 0.0
    for x, (_, _, w) in zip(xs, BANDS):
        if x is not None:
            weighted += w * x
            total += w
    return weighted / total if total else None


def side_of(xs):
    """'vlevo' / 'stred' / 'vpravo' / 'zadna' – kam čára na snímku vede."""
    e = line_error(xs)
    if e is None:
        return "zadna"
    if e < -SIDE_LIMIT:
        return "vlevo"
    if e > SIDE_LIMIT:
        return "vpravo"
    return "stred"
