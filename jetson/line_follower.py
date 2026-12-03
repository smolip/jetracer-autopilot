"""
Sledování černé čáry na světlém (nazelenalém) podkladu.

Detekce: ve spodní části obrazu (kousek před autem) se hledají pixely výrazně
tmavší než jejich okolí v tomtéž řádku (black-hat), takže nezáleží na celkovém
osvětlení ani na tmavších okrajích obrazu. Z tmavých oblastí se vybere ta, která
sahá až dolů pod auto a je nejblíž místu, kde byla čára minule (stíny a předměty
v dálce dolů nesahají). Pak se spočítá její střed v několika vodorovných pásech.

Místo kontrastu může polohy čáry v pásech předpovídat neuronová síť LineNet
(linenet.py), která navíc hlásí překážku na trase – pak auto zastaví.
Odchylka středu čáry od středu obrazu jde do PD regulátoru, který natáčí kola tak,
aby čára byla uprostřed.
"""
import time

import cv2
import numpy as np

from linenet_spec import BANDS  # pásy, ve kterých se hledá čára (společné se sítí)

LOST_HOLD_S = 0.25  # jak dlouho po ztrátě čáry ještě jet podle posledního řízení
# Hledání ztracené čáry: couvnout s koly natočenými od čáry (příď se tím stočí k ní),
# pak jet pomalu dopředu s plným rejdem směrem, kde byla čára naposledy.
REVERSE_S = 1.2
SEARCH_S = 1.5
SCALE = 2          # detekce běží na 2× zmenšeném obraze (rychlost)
DERIV_SMOOTH = 0.3  # vyhlazení derivace (0..1, menší = hladší)
BG_KERNEL = (61, 1)  # šířka okolí (zmenšené px) – čára musí být užší
MIN_AREA = 0.0015    # nejmenší plocha čáry (podíl oblasti hledání)
REACH_BOTTOM = 0.6   # čára musí sahat aspoň do 60 % výšky oblasti hledání (blízko auta)
BLOCKED_ON = 0.6     # pravděpodobnost překážky, od které auto zastaví…
BLOCKED_OFF = 0.4    # …a pod kterou se zase rozjede (hystereze proti cukání)
BLOCKED_FRAMES = 2   # kolik snímků po sobě musí překážku hlásit


class LineFollower:
    def __init__(self):
        # parametry nastavitelné ze stránky
        self.speed = 0.2
        self.min_throttle = 0.22  # pod tímhle plynem auto (hlavně s koly na plný rejd) nepojede
        self.ai_smooth = 0.5  # vyhlazení polohy čáry z AI mezi snímky (0 = vůbec, 0.9 = hodně)
        self.ai_prev = None
        self.kp = 1.0
        self.kd = 0.08
        self.contrast = 40  # o kolik musí být čára tmavší než okolí (jas 0-255)
        self.invert = False
        self.use_ai = False
        self.stop_obstacle = True
        self.ai = None  # linenet.LineNet, nastaví server
        self.blocked_p = None  # pravděpodobnost překážky z AI (None = neznámá)
        self.blocked = False
        self.blocked_count = 0
        self.detector = "kontrast"  # čím se čára skutečně hledala v posledním snímku
        self.contrast_xs = None  # poslední výsledek detekce podle kontrastu (popisky pro AI data)
        self.last_xs = None  # poslední polohy čáry v pásech (z kontrastu nebo AI)
        # stav
        self.prev_error = 0.0
        self.prev_t = None
        self.deriv = 0.0
        self.last_seen = 0.0
        self.steering = 0.0
        self.throttle = 0.0
        self.found = False
        self.line_x = None  # kde byla čára minule (dole, zmenšené px)
        self.last_dir = 0   # kam čára naposledy utíkala: -1 vlevo, +1 vpravo
        self.mode = "sleduje"  # sleduje / drzi / couva / hleda / stoji
        self.mode_t = 0.0
        self.error = 0.0

    def reset(self):
        self.prev_error = 0.0
        self.prev_t = None
        self.deriv = 0.0
        self.last_seen = 0.0
        self.steering = 0.0
        self.throttle = 0.0
        self.found = False
        self.line_x = None  # kde byla čára minule (dole, zmenšené px)
        self.last_dir = 0   # kam čára naposledy utíkala: -1 vlevo, +1 vpravo
        self.mode = "sleduje"  # sleduje / drzi / couva / hleda / stoji / prekazka
        self.mode_t = 0.0
        self.blocked = False
        self.blocked_count = 0
        self.ai_prev = None

    def set_params(self, p):
        self.speed = max(0.0, min(0.6, float(p.get("speed", self.speed))))
        self.min_throttle = max(0.0, min(0.5, float(p.get("min_throttle", self.min_throttle))))
        self.ai_smooth = max(0.0, min(0.9, float(p.get("ai_smooth", self.ai_smooth))))
        self.kp = max(0.0, min(5.0, float(p.get("kp", self.kp))))
        self.kd = max(0.0, min(1.0, float(p.get("kd", self.kd))))
        self.contrast = int(max(5, min(150, float(p.get("contrast", self.contrast)))))
        self.invert = bool(p.get("invert", self.invert))
        self.use_ai = bool(p.get("ai", self.use_ai))
        self.stop_obstacle = bool(p.get("stop_obstacle", self.stop_obstacle))

    def detect_contrast(self, frame):
        """Detekce podle kontrastu. Vrací (polohy čáry v pásech -1..1 nebo None, maska).
        Maska je v souřadnicích zmenšeného obrazu (SCALE)."""
        h, w = frame.shape[0] // SCALE, frame.shape[1] // SCALE
        top = int(BANDS[0][0] * h)
        bottom = int(BANDS[-1][1] * h)
        full_top = int(BANDS[0][0] * frame.shape[0])
        full_bottom = int(BANDS[-1][1] * frame.shape[0])
        roi = cv2.resize(frame[full_top:full_bottom], (w, bottom - top), interpolation=cv2.INTER_AREA)
        v = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 2]
        darkness = cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, BG_KERNEL))
        mask = (darkness > self.contrast).astype(np.uint8) * 255
        # spojí přerušené kousky tenké čáry (bez rozmazání a OPEN, které tenkou čáru v dálce smazaly)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        roi_h = mask.shape[0]
        ref_x = self.line_x if self.line_x is not None else w / 2.0
        best, best_score = None, None
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < MIN_AREA * mask.size or y + bh < REACH_BOTTOM * roi_h:
                continue
            # níž sahající a bližší minulé poloze = lepší
            score = (y + bh) / roi_h - 0.7 * abs(centroids[i][0] - ref_x) / w
            if best_score is None or score > best_score:
                best, best_score = i, score
        xs = [None] * len(BANDS)
        if best is None:
            return xs, mask
        mask = (labels == best).astype(np.uint8) * 255
        rows = np.nonzero(mask.max(axis=1))[0]
        bottom_cols = np.nonzero(mask[rows[-1]])[0]
        self.line_x = float(bottom_cols.mean())

        for i, (y0f, y1f, _) in enumerate(BANDS):
            y0 = int(y0f * h) - top
            y1 = int(y1f * h) - top
            cols = np.nonzero(mask[y0:y1].sum(axis=0))[0]
            if len(cols):
                xs[i] = (float(cols.mean()) - w / 2.0) / (w / 2.0)
        return xs, mask

    def detect(self, frame):
        """Vrací (odchylka -1..1 nebo None, maska nebo None, body (x, y) v plném obraze)."""
        mask = None
        if self.use_ai and self.ai is not None:
            self.ai.ensure_loaded()  # přenačte model, když se na stránce Trénink změnil
        if self.use_ai and self.ai is not None and self.ai.ready():
            xs, _, self.blocked_p = self.ai.predict(frame)
            xs = self._smooth(xs)
            self.detector = "ai"
        else:
            self.blocked_p = None
            xs, mask = self.detect_contrast(frame)
            self.contrast_xs = xs
            self.detector = "kontrast"

        self.last_xs = xs
        h, w = frame.shape[:2]
        points = []
        total_w = 0.0
        weighted = 0.0
        for x, (y0f, y1f, weight) in zip(xs, BANDS):
            if x is None:
                continue
            points.append((int((x + 1.0) * w / 2.0), int((y0f + y1f) / 2.0 * h)))
            weighted += weight * x
            total_w += weight
        if total_w == 0:
            return None, mask, []
        error = weighted / total_w
        # směr, kam čára utíká: vzdálený bod vs. blízký (zatáčka), jinak odchylka
        trend = (points[0][0] - points[-1][0]) / (w / 2.0) if len(points) >= 2 else 0.0
        hint = trend if abs(trend) > abs(error) else error
        if abs(hint) > 0.1:
            self.last_dir = 1 if hint > 0 else -1
        return error, mask, points

    def update(self, frame):
        """Zpracuje snímek, spočítá řízení a plyn, vrátí snímek s vyznačenou detekcí."""
        now = time.time()
        error, mask, points = self.detect(frame)
        self._update_blocked()

        if error is not None:
            self.found = True
            self.error = error
            self.last_seen = now
            dt = (now - self.prev_t) if self.prev_t else 0.0
            if dt > 0:
                raw = (error - self.prev_error) / dt
                self.deriv += DERIV_SMOOTH * (raw - self.deriv)
            self.prev_error = error
            self.prev_t = now
            # čára vpravo (error > 0) → zatočit doprava = záporné steering
            steer = -(self.kp * error + self.kd * self.deriv)
            if self.invert:
                steer = -steer
            self.steering = max(-1.0, min(1.0, steer))
            # v ostré zatáčce zpomalit
            # (ne pod min_throttle – jinak se auto v ostré zatáčce zastaví a už se nerozjede)
            self.throttle = self.speed * (1.0 - 0.5 * min(1.0, abs(error)))
            if self.speed > 0:
                self.throttle = max(self.min_throttle, self.throttle)
            self.mode = "sleduje"
        else:
            self.found = False
            self.prev_t = None
            self.deriv = 0.0
            self._recover(now)

        if self.blocked and self.stop_obstacle:
            self.throttle = 0.0
            self.mode = "prekazka"
        return self._draw(frame, mask, points)

    def _smooth(self, xs):
        """Klouzavý průměr polohy čáry z AI – síť se snímek od snímku trochu chvěje
        a derivační složka regulátoru by to zesilovala (auto pak kmitá)."""
        a = self.ai_smooth
        prev = self.ai_prev
        if prev is not None and a > 0:
            xs = [x if x is None or p is None else a * p + (1 - a) * x for x, p in zip(xs, prev)]
        self.ai_prev = xs
        return xs

    def _update_blocked(self):
        p = self.blocked_p
        if p is None:
            self.blocked, self.blocked_count = False, 0
            return
        if not self.blocked:
            self.blocked_count = self.blocked_count + 1 if p > BLOCKED_ON else 0
            self.blocked = self.blocked_count >= BLOCKED_FRAMES
        elif p < BLOCKED_OFF:
            self.blocked, self.blocked_count = False, 0

    def _recover(self, now):
        """Čára ztracená: chvíli jet dál, pak couvnout a hledat ve směru, kde byla."""
        lost = now - self.last_seen
        if self.mode in ("sleduje", "prekazka"):
            self.mode = "drzi"
        if self.mode == "drzi" and lost > LOST_HOLD_S:
            if self.last_dir == 0:
                self.mode = "stoji"
            else:
                self.mode, self.mode_t = "couva", now
        if self.mode == "couva" and now - self.mode_t > REVERSE_S:
            self.mode, self.mode_t = "hleda", now
        if self.mode == "hleda" and now - self.mode_t > SEARCH_S:
            self.mode = "stoji"  # vzdát to, ať auto neodjede neznámo kam

        toward = -self.last_dir  # steering směrem k čáře (záporné = doprava)
        if self.invert:
            toward = -toward
        move = max(self.speed, self.min_throttle)
        if self.mode == "couva":
            self.steering, self.throttle = -toward, -move
        elif self.mode == "hleda":
            self.steering, self.throttle = toward, move * 0.8
        elif self.mode == "stoji":
            self.steering, self.throttle = 0.0, 0.0
        # "drzi": řízení i plyn zůstávají z posledního snímku s čárou

    def _draw(self, frame, mask, points):
        h, w = frame.shape[:2]
        top = int(BANDS[0][0] * h)
        bottom = int(BANDS[-1][1] * h)
        out = frame  # kreslí se rovnou do snímku (ušetří kopii)
        if mask is not None:
            # detekovaná čára zeleně
            roi = out[top:bottom]
            big = cv2.resize(mask, (w, bottom - top), interpolation=cv2.INTER_NEAREST) > 0
            roi[big] = (0.4 * roi[big] + (0, 153, 0)).astype(np.uint8)
        elif len(points) >= 2:
            # AI: čára, jak ji vidí síť (fialově)
            cv2.polylines(out, [np.array(points, np.int32)], False, (255, 0, 255), 3)
        cv2.rectangle(out, (0, top), (w - 1, bottom), (255, 255, 0), 1)
        cv2.line(out, (w // 2, top), (w // 2, bottom), (255, 255, 255), 1)
        for x, y in points:
            cv2.circle(out, (x, y), 6, (0, 0, 255), -1)
        if self.blocked:
            text = "PREKAZKA ({:.0%}) - {}".format(self.blocked_p, "STOJIM" if self.stop_obstacle else "jen hlasim")
            color = (0, 0, 255)
        elif self.found:
            text = "{}  cara: {:+.2f}  rizeni: {:+.2f}  plyn: {:.2f}".format(
                "AI" if self.detector == "ai" else "KONTRAST", self.error, self.steering, self.throttle)
            color = (0, 255, 0)
        else:
            text = {"drzi": "CARA ZTRACENA", "couva": "HLEDAM CARU - COUVAM",
                    "hleda": "HLEDAM CARU", "stoji": "CARA NENALEZENA - STOJIM"}.get(self.mode, "CARA NENALEZENA")
            color = (0, 0, 255)
        cv2.putText(out, text, (10, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, text, (10, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        return out
