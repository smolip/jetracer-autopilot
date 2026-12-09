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
# Ztracená čára: couvnout s koly natočenými OD čáry (příď se tím stočí k ní) a pak jet
# s plným rejdem K čáře – tříbodové otočení, opakuje se až MAX_ATTEMPTS×, pak auto stojí.
# Zaseknutí (dává plyn, ale obraz se nemění – stín, překážka): krátce couvnout po vlastní
# stopě (posledních HISTORY_S s povelů obráceně) a pak hledat čáru stejně jako výš.
HISTORY_S = 4.0
GOOD_ERR = 0.5        # „dobrá jízda“ = čára nalezená, odchylka menší než tohle a auto se hýbe
RETRACE_MIN_S = 0.6   # couvnout aspoň tolik (odlepit se od stínu / překážky)
RETRACE_MAX_S = 1.0
MAX_ATTEMPTS = 8      # malých posunů při hledání čáry (každý ~1,5 s), pak auto stojí
FLIP_AFTER = 4        # po tolika neúspěšných posunech zkusit druhou stranu
MAX_STUCK = 3         # couvnutí kvůli zaseknutí za sebou, pak auto stojí
RESET_FRAMES = 10     # po tolika snímcích jízdy po čáře (~0,5 s) se počítadla pokusů vynulují
STILL_DIFF = 1.2      # změna obrazu mezi snímky (jas 0–255), pod kterou auto „stojí“
                      # (naměřeno: stojí 0,3–0,5, jede 2–5)
STUCK_S = 1.5         # tak dlouho dává plyn a obraz se nemění → zaseknuté
REVERSE_S = 0.6   # malý posun dozadu s koly od čáry
SEARCH_S = 0.9    # malý posun dopředu s plným rejdem k čáře
SCALE = 2          # detekce běží na 2× zmenšeném obraze (rychlost)
DERIV_SMOOTH = 0.3  # vyhlazení derivace (0..1, menší = hladší)
BG_KERNEL = (61, 1)  # šířka okolí (zmenšené px) – čára musí být užší
MIN_AREA = 0.0015    # nejmenší plocha čáry (podíl oblasti hledání)
REACH_BOTTOM = 0.6   # čára musí sahat aspoň do 60 % výšky oblasti hledání (blízko auta)
BLOCKED_ON = 0.7     # pravděpodobnost překážky, od které auto zastaví…
BLOCKED_OFF = 0.4    # …a pod kterou se zase rozjede (hystereze proti cukání)
BLOCKED_FRAMES = 3   # kolik snímků po sobě musí překážku hlásit
RESUME_FRAMES = 10   # po zastavení („zaseknuto“) se rozjede, když čáru tolik snímků po sobě vidí
# Objíždění překážky – manévr podle času (auto nemá enkodéry ani dálkoměr).
# Fáze: (název, délka v s při „délce objížďky“ 1.0, řízení × strana, plyn × rychlost)
AVOID_PHASES = [
    ("ceka", 0.6, 0.0, 0.0),     # překážka zmizí (ruka)? → jet dál
    ("couva", 0.6, 0.0, -1.0),   # místo na zatočení
    ("ven", 0.7, 1.0, 1.0),      # vybočit do strany
    ("rovne", 0.9, 0.0, 1.0),    # podél překážky
    ("zpet", 1.4, -1.0, 1.0),    # zatočit zpátky k čáře
    ("hleda", 2.5, -0.5, 0.8),   # mírně k čáře, dokud ji nenajde
]
AVOID_STUCK_S = 0.5     # při vybočování / jízdě kolem se auto nehýbe → asi zeď, zkusit druhou stranu
AVOID_MIN_DIFF = 0.05   # menší rozdíl volna vlevo/vpravo = nerozhodně → strana, kam se stáčela čára
FLOOR_DIST = 30         # barevná vzdálenost (Lab) od podlahy, od které pixel „není podlaha“
AVOID_COOLDOWN_S = 1.5  # po objetí chvíli ignorovat překážky (okraj té objeté bývá ještě vidět)
AVOID_TEXT = {"ceka": "překážka – čekám, jestli zmizí", "couva": "objíždím – couvám", "ven": "objíždím – vybočuji",
              "rovne": "objíždím – jedu kolem", "zpet": "objíždím – vracím se k čáře", "hleda": "objíždím – hledám čáru",
              "vraci": "tudy to nejde – couvám a zkusím druhou stranu"}


class LineFollower:
    def __init__(self):
        # parametry nastavitelné ze stránky
        self.speed = 0.2
        self.min_throttle = 0.22  # pod tímhle plynem auto (hlavně s koly na plný rejd) nepojede
        self.ai_smooth = 0.5  # vyhlazení polohy čáry z AI mezi snímky (0 = vůbec, 0.9 = hodně)
        self.ai_prev = None
        self.retrace = True  # při ztrátě / zaseknutí couvnout po své stopě
        self.active = False  # nastavuje Drive: True = autopilot opravdu řídí
        self.kp = 1.0
        self.kd = 0.08
        self.contrast = 40  # o kolik musí být čára tmavší než okolí (jas 0-255)
        self.invert = False
        self.use_ai = False
        self.stop_obstacle = True
        self.avoid = False  # True = překážku objet, False = stát a čekat
        self.avoid_side = "auto"  # auto / left / right
        self.avoid_scale = 1.0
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
        self.reset()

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
        self.mode = "sleduje"  # sleduje / drzi / navrat / hleda / couva / stoji / zaseknuto / prekazka
        self.mode_t = 0.0
        self.blocked = False
        self.blocked_count = 0
        self.ai_prev = None
        self.history = []  # [(t, dt, řízení, plyn, hýbe se)] posledních HISTORY_S s
        self.last_good_t = 0.0
        self.attempts = 0
        self.stuck_count = 0
        self.follow_frames = 0
        self.search_side = 0
        self.resume_count = 0
        self.avoid_phase = None
        self.avoid_t = 0.0
        self.avoid_done_t = 0.0
        self.avoid_dir = 1.0     # kam se zrovna objíždí: +1 vlevo, -1 vpravo
        self.avoid_info = ""     # proč zrovna tahle strana
        self.avoid_flipped = False
        self.avoid_fwd = []      # [(řízení, s)] dosavadní jízda vpřed při objížďce (pro couvnutí zpět)
        self.avoid_back = []     # naplánované couvání před pokusem z druhé strany
        self.replay = []  # naplánované couvání po stopě: [(do kdy, řízení, plyn)]
        self.still_since = None
        self.motion = None  # jak moc se obraz mění (pohyb auta)
        self.prev_small = None
        self.prev_update_t = None
        self.note = ""  # proč auto zrovna couvá (pro stránku)

    def set_params(self, p):
        self.speed = max(0.0, min(0.6, float(p.get("speed", self.speed))))
        self.min_throttle = max(0.0, min(0.5, float(p.get("min_throttle", self.min_throttle))))
        self.ai_smooth = max(0.0, min(0.9, float(p.get("ai_smooth", self.ai_smooth))))
        self.retrace = bool(p.get("retrace", self.retrace))
        self.kp = max(0.0, min(5.0, float(p.get("kp", self.kp))))
        self.kd = max(0.0, min(1.0, float(p.get("kd", self.kd))))
        self.contrast = int(max(5, min(150, float(p.get("contrast", self.contrast)))))
        self.invert = bool(p.get("invert", self.invert))
        self.use_ai = bool(p.get("ai", self.use_ai))
        self.stop_obstacle = bool(p.get("stop_obstacle", self.stop_obstacle))
        self.avoid = bool(p.get("avoid", self.avoid))
        if p.get("avoid_side") in ("auto", "left", "right"):
            self.avoid_side = p["avoid_side"]
        self.avoid_scale = max(0.3, min(3.0, float(p.get("avoid_scale", self.avoid_scale))))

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
        dt = now - self.prev_update_t if self.prev_update_t else 0.0
        self.prev_update_t = now
        self._update_motion(frame)
        error, mask, points = self.detect(frame)
        self._update_blocked()
        self.found = error is not None
        if self.found:
            self.error = error

        if now - self.avoid_done_t < AVOID_COOLDOWN_S:
            self.blocked, self.blocked_count = False, 0
        if (self.active and self.blocked and self.stop_obstacle and self.avoid
                and self.mode not in ("objizdi", "zaseknuto")):
            self._start_avoid(now)
        if self.mode == "objizdi":
            self._avoid_step(now, error, frame, dt)
        elif self.mode == "zaseknuto":
            self._wait_for_line(now, error)
        elif self.mode == "navrat":
            self._replay_step(now)
        elif error is not None:
            self._follow(error, now)
        elif error is None:
            self.prev_t = None
            self.deriv = 0.0
            self._recover(now)

        if self.active and self.mode not in ("navrat", "objizdi"):
            if self.mode == "sleduje":  # při hledání čáry se zaseknutí nehlídá
                self._check_stuck(now)
            else:
                self.still_since = None
            self._remember(now, dt)
        if self.blocked and self.stop_obstacle and self.mode not in ("objizdi", "zaseknuto"):
            self.throttle = 0.0
            self.mode = "prekazka"
        return self._draw(frame, mask, points)

    def _wait_for_line(self, now, error):
        """Auto to vzdalo a stojí. Když ho někdo postaví na čáru (vidí ji spolehlivě ~0,5 s),
        samo se rozjede – bez sahání na ovladač."""
        self.steering = self.throttle = 0.0
        if error is not None and abs(error) < GOOD_ERR and not self.blocked:  # ne do překážky
            self.resume_count += 1
        else:
            self.resume_count = 0
        if self.resume_count >= RESUME_FRAMES:
            self.resume_count = 0
            self.attempts = self.stuck_count = 0
            self.prev_t = None
            self.deriv = 0.0
            print("Autopilot – čára zase vidět, jedu dál.", flush=True)
            self._follow(error, now)

    # --- objíždění překážky ------------------------------------------------------------

    def _start_avoid(self, now):
        self.mode = "objizdi"
        self.avoid_phase, self.avoid_t = 0, now
        self.avoid_flipped = False
        self.avoid_fwd, self.avoid_back = [], []
        self.avoid_info = ""
        self.note = AVOID_TEXT["ceka"]
        print("Autopilot – překážka, čekám, jestli zmizí.", flush=True)

    def free_sides(self, frame):
        """Kolik volné podlahy je vlevo a vpravo (0..1). V každém sloupci obrazu se odspodu
        (od auta) hledá první místo, které není podlaha – liší se barvou od podlahy těsně
        před autem nebo tam je hrana. Čím výš volno sahá, tím dál je překážka. Kabel se nepočítá."""
        h = frame.shape[0]
        top, bottom = int(0.3 * h), int(BANDS[-1][1] * h)
        small = cv2.resize(frame[top:bottom], (96, 48), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        # barva podlahy těsně před autem, po sloupcích se širokým okolím (objektiv ztmavuje okraje)
        ref = np.median(lab[-4:], axis=0)
        ref = np.stack([np.median(ref[max(0, x - 16): x + 16], axis=0) for x in range(ref.shape[0])])
        dist = np.sqrt(((lab - ref[None]) ** 2).sum(axis=2))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150) > 0
        cable = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))) > 25
        cable = cv2.dilate(cable.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        occ = (((dist > FLOOR_DIST) | edges) & ~cable).astype(np.uint8)
        occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # pryč kresba podlahy
        rows = occ[::-1]  # odspodu
        H, W = occ.shape
        depth = np.where(rows.any(axis=0), rows.argmax(axis=0), H) / float(H)
        depth = np.convolve(depth, np.ones(5) / 5, mode="same")
        # sloupce u středu váží víc – tudy auto při zatáčení projede nejdřív
        wgt = 1.0 - 0.7 * np.abs(np.arange(W) - (W - 1) / 2.0) / (W / 2.0)
        left = float((depth * wgt)[: W // 2].sum() / wgt[: W // 2].sum())
        right = float((depth * wgt)[W // 2:].sum() / wgt[W // 2:].sum())
        return left, right

    def _choose_side(self, frame):
        """Na kterou stranu objet: pevně podle nastavení, nebo podle volného místa v obraze."""
        if self.avoid_side in ("left", "right"):
            self.avoid_dir = 1.0 if self.avoid_side == "left" else -1.0
            self.avoid_info = "podle nastavení"
        else:
            left, right = self.free_sides(frame)
            if abs(left - right) >= AVOID_MIN_DIFF:
                self.avoid_dir = 1.0 if left > right else -1.0
                why = "víc místa"
            else:  # nerozhodně → tam, kam se stáčela čára (kratší cesta zpátky)
                self.avoid_dir = -1.0 if self.last_dir > 0 else 1.0
                why = "nerozhodně, podle čáry"
            self.avoid_info = "volno L {:.0%} / P {:.0%}, {}".format(left, right, why)
        print("Autopilot – objíždím {} ({}).".format(self._side_name(), self.avoid_info), flush=True)

    def _side_name(self):
        return "vlevo" if self.avoid_dir > 0 else "vpravo"

    def _flip_avoid(self, now):
        """Tudy to nejde (zeď, další překážka) → couvnout po stejné dráze zpátky a zkusit druhou stranu."""
        self.avoid_flipped = True
        self.avoid_back = []
        t = now
        for steer, dur in reversed(self.avoid_fwd):  # couvání se stejným rejdem jede po stejném oblouku
            t += dur
            self.avoid_back.append((t, steer))
        self.avoid_fwd = []
        self.avoid_dir = -self.avoid_dir
        self.avoid_info = "první strana nešla"
        self.still_since = None
        print("Autopilot – tudy to nejde, couvám a objedu {}.".format(self._side_name()), flush=True)

    def _avoid_step(self, now, error, frame, dt):
        move = max(self.speed, self.min_throttle)
        if self.avoid_back:  # couvání zpět před pokusem z druhé strany
            while self.avoid_back and now >= self.avoid_back[0][0]:
                self.avoid_back.pop(0)
            if self.avoid_back:
                self.steering, self.throttle = self.avoid_back[0][1], -move
                self.note = AVOID_TEXT["vraci"]
                return
            self.avoid_phase = [n for n, *_ in AVOID_PHASES].index("ven")
            self.avoid_t = now

        name, dur, steer, thr = AVOID_PHASES[self.avoid_phase]
        elapsed = now - self.avoid_t
        resume = False
        if name == "ceka" and not self.blocked and elapsed > 0.2:
            resume = True  # překážka zmizela sama
        elif name in ("zpet", "hleda") and error is not None and elapsed > 0.3:
            resume = True  # čára zase před autem
        if resume:
            self.mode, self.note = "sleduje", ""
            self.avoid_phase = None
            self.prev_t = None
            self.deriv = 0.0
            self.blocked, self.blocked_count = False, 0
            if name != "ceka":
                self.avoid_done_t = now
            print("Autopilot – objížďka hotová, jedu po čáře." if name != "ceka"
                  else "Autopilot – překážka zmizela, jedu dál.", flush=True)
            if error is not None:
                self._follow(error, now)
            return

        # vybočuje / jede kolem, ale nehýbe se → asi zeď / další překážka → druhá strana
        # (hlášení „překážka“ z AI se tu nepoužívá – objížděnou překážku auto při vybočení ještě vidí)
        if name in ("rovne", "zpet") or (name == "ven" and elapsed > 0.25):  # (časovač běží přes fáze)
            still = self.motion is not None and self.motion < STILL_DIFF
            self.still_since = (self.still_since or now) if still else None
            wall = still and now - self.still_since > AVOID_STUCK_S
            if wall:
                if self.avoid_flipped:
                    self._give_up_avoid("Překážku jsem neobjel ani z jedné strany – postav auto na čáru.")
                    return
                self._flip_avoid(now)
                self._avoid_step(now, error, frame, dt)
                return
        else:
            self.still_since = None

        if elapsed > dur * (1.0 if name == "ceka" else self.avoid_scale):
            if name == "ceka":
                self._choose_side(frame)  # auto stojí → obraz je ostrý, rozhodne se teď
            self.avoid_phase += 1
            self.avoid_t = now
            if self.avoid_phase >= len(AVOID_PHASES):
                self._give_up_avoid("Po objetí překážky jsem nenašel čáru – postav auto na čáru.")
                return
            name, dur, steer, thr = AVOID_PHASES[self.avoid_phase]
        side = self.avoid_dir  # kladné řízení = doleva
        if self.invert:
            side = -side
        self.steering = steer * side
        self.throttle = thr * move
        if name in ("ven", "rovne") and 0 < dt < 0.5:
            self.avoid_fwd.append((self.steering, dt))
        self.note = AVOID_TEXT[name] + ("" if name == "ceka" else " {} ({})".format(self._side_name(), self.avoid_info))

    def _give_up_avoid(self, note):
        self.mode, self.note = "zaseknuto", note
        self.steering = self.throttle = 0.0
        self.avoid_back = []
        print("Autopilot – " + note, flush=True)

    def _follow(self, error, now):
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
        self.note = ""
        self.follow_frames += 1
        if self.follow_frames >= RESET_FRAMES:  # zase jede po čáře → hledání se počítá znovu
            self.attempts = 0
            self.stuck_count = 0
        moving = self.motion is None or self.motion > STILL_DIFF
        if abs(error) < GOOD_ERR and moving:
            self.last_good_t = now

    # --- pohyb, historie, couvání po stopě ------------------------------------------

    def _update_motion(self, frame):
        """Odhad, jestli se auto hýbe: jak moc se mění spodní část obrazu (podlaha)."""
        h = frame.shape[0]
        small = cv2.cvtColor(cv2.resize(frame[h // 2:], (80, 30), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
        small = cv2.GaussianBlur(small, (3, 3), 0).astype(np.int16)
        if self.prev_small is not None:
            d = float(np.abs(small - self.prev_small).mean())
            self.motion = d if self.motion is None else self.motion + 0.4 * (d - self.motion)
        self.prev_small = small

    def _remember(self, now, dt):
        if dt <= 0 or dt > 0.5:
            return
        moving = self.motion is not None and self.motion > STILL_DIFF
        self.history.append((now, dt, self.steering, self.throttle, moving))
        while self.history and now - self.history[0][0] > HISTORY_S:
            self.history.pop(0)

    def _check_stuck(self, now):
        """Dává plyn, ale obraz se nemění → zaseknuté (stín, překážka, malý plyn) → couvnout."""
        pushing = abs(self.throttle) >= 0.9 * self.min_throttle and self.min_throttle > 0
        if not pushing or self.motion is None or self.motion > STILL_DIFF or self.blocked:
            self.still_since = None
            return
        if self.still_since is None:
            self.still_since = now
        elif now - self.still_since > STUCK_S and self.retrace:
            self.still_since = None
            self._start_retrace(now, "zaseknuté")
            if self.mode == "navrat":
                self._replay_step(now)  # couvat hned tímhle snímkem

    def _start_retrace(self, now, why):
        """Couvne po své stopě na místo, kde naposledy dobře jelo (obrácené povely z historie)."""
        if self.stuck_count >= MAX_STUCK:
            self.mode, self.note = "zaseknuto", "Zaseknuté {}× za sebou – postav auto na čáru.".format(MAX_STUCK)
            self.steering = self.throttle = 0.0
            return
        self.stuck_count += 1
        since = min(self.last_good_t - 0.3, now - RETRACE_MIN_S)
        take = [e for e in self.history if e[0] >= since and e[4]]  # jen úseky, kdy se opravdu jelo
        if not take:  # žádná historie s pohybem → aspoň kousek couvnout rovně
            take = [(now, RETRACE_MIN_S, 0.0, self.min_throttle, True)]
        total = 0.0
        plan = []
        for t, dt, steer, thr, _ in reversed(take):
            if total >= RETRACE_MAX_S:
                break
            total += dt
            plan.append((total, steer, -max(abs(thr), self.min_throttle)))
        if total < RETRACE_MIN_S:  # aspoň kousek rovně dozadu
            total = RETRACE_MIN_S
            plan.append((total, 0.0, -self.min_throttle))
        self.history = [e for e in self.history if e[0] < since]
        self.replay = [(now + t, steer, thr) for t, steer, thr in plan]
        self.mode, self.mode_t = "navrat", now
        self.note = "{}: couvám {:.1f} s po své stopě".format(why, total)
        print("Autopilot – " + self.note, flush=True)

    def _replay_step(self, now):
        while self.replay and self.replay[0][0] < now:
            self.replay.pop(0)
        if self.replay:
            _, self.steering, self.throttle = self.replay[0]
            return
        # dojeto zpátky: když je čára vidět, jede se dál, jinak ji jít hledat
        self.prev_t = None
        self.deriv = 0.0
        self.last_seen = now
        if self.found:
            self.mode, self.mode_t = "sleduje", now
        else:
            self._start_search(now)
        self.steering = self.throttle = 0.0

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

    def _start_search(self, now):
        """Malý posun k čáře: kousek couvnout s koly od čáry (příď se stočí k ní),
        pak kousek vpřed s plným rejdem k ní. Opakuje se; po FLIP_AFTER zkusí druhou stranu."""
        self.follow_frames = 0
        if self.attempts >= MAX_ATTEMPTS:
            self.mode, self.note = "zaseknuto", "Čáru jsem nenašel ani po {} pokusech – postav auto na čáru.".format(MAX_ATTEMPTS)
            self.steering = self.throttle = 0.0
            return
        if self.attempts == 0:
            self.search_side = self.last_dir or 1
        elif self.attempts == FLIP_AFTER:
            self.search_side = -self.search_side  # čára asi utekla na druhou stranu
        self.attempts += 1
        self.mode, self.mode_t = "couva", now
        self.note = "hledám čáru {} (pokus {}/{})".format(
            "vpravo" if self.search_side > 0 else "vlevo", self.attempts, MAX_ATTEMPTS)
        print("Autopilot – " + self.note, flush=True)

    def _recover(self, now):
        """Čára ztracená: chvíli jet dál, pak tříbodovým otočením hledat ve směru, kde byla."""
        lost = now - self.last_seen
        if self.mode in ("sleduje", "prekazka"):
            self.mode = "drzi"
        if self.mode == "drzi" and lost > LOST_HOLD_S:
            self._start_search(now)
        if self.mode == "couva" and now - self.mode_t > REVERSE_S:
            self.mode, self.mode_t = "hleda", now
        if self.mode == "hleda" and now - self.mode_t > SEARCH_S:
            self._start_search(now)  # další pokus (nebo konec)

        toward = -(self.search_side or self.last_dir)  # steering směrem k čáře (záporné = doprava)
        if self.invert:
            toward = -toward
        move = max(self.speed, self.min_throttle)
        if self.mode == "couva":
            self.steering, self.throttle = -toward, -move
        elif self.mode == "hleda":
            self.steering, self.throttle = toward, move * 0.8
        elif self.mode in ("stoji", "zaseknuto"):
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
        if self.blocked and self.mode != "objizdi":
            text = "PREKAZKA ({:.0%}) - {}".format(self.blocked_p, "STOJIM" if self.stop_obstacle else "jen hlasim")
            color = (0, 0, 255)
        elif self.found and self.mode == "sleduje":
            text = "{}  cara: {:+.2f}  rizeni: {:+.2f}  plyn: {:.2f}".format(
                "AI" if self.detector == "ai" else "KONTRAST", self.error, self.steering, self.throttle)
            color = (0, 255, 0)
        else:
            text = {"drzi": "CARA ZTRACENA", "couva": "HLEDAM CARU - COUVAM",
                    "hleda": "HLEDAM CARU", "stoji": "CARA NENALEZENA - STOJIM",
                    "navrat": "VRACIM SE PO STOPE", "zaseknuto": "ZASEKNUTO - POSTAV AUTO NA CARU",
                    "objizdi": "OBJIZDIM PREKAZKU" + ("" if self.avoid_phase == 0 else
                                                      " " + ("VLEVO" if self.avoid_dir > 0 else "VPRAVO"))
                    }.get(self.mode, "CARA NENALEZENA")
            color = (0, 0, 255)
        cv2.putText(out, text, (10, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, text, (10, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        return out
