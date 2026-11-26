"""
Dataset pro LineNet: podlahy, snímky a jejich popisky + přehled, kolik ještě chybí.

Uložení (vše v data/, mimo git):
  data/floors.json             {"floors": [{id, name, role, created}], "current": id}
  data/samples/<jméno>.jpg     snímek z kamery 640×360
  data/samples/<jméno>.json    {floor, t, xs, cv_xs, blocked, checked, steer, throttle, auto}

xs      – poloha čáry v pásech (-1..1 nebo null), na začátku z detekce podle kontrastu,
          po kontrole na stránce Labelování opravená člověkem
cv_xs   – co našla detekce podle kontrastu (nemění se → baseline pro srovnání s AI)
blocked – před autem je překážka (při nahrávání držené LB, jde opravit)
role    – "train" (trénink) nebo "test" (jen pro měření, síť ji nikdy neuvidí)
"""
import glob
import json
import os
import re
import threading
import time

import cv2

from linenet_spec import N, side_of

NAME_RE = re.compile(r"^[0-9-]+$")
FLOOR_ID_RE = re.compile(r"^f[0-9]+$")

# Kolik dat chceme na jednu podlahu (podle role). Čísla odpovídají PLAN.md.
TARGETS = {
    "train": {"count": 400, "blocked": 80, "vlevo": 60, "vpravo": 60, "stred": 100, "zadna": 20},
    "test": {"count": 200, "blocked": 40, "vlevo": 30, "vpravo": 30, "stred": 50, "zadna": 10},
}
MIN_TRAIN_FLOORS = 3
MIN_TEST_FLOORS = 1
SIDE_TEXT = {"vlevo": "se zatáčkou doleva", "vpravo": "se zatáčkou doprava",
             "stred": "s čárou uprostřed", "zadna": "bez čáry (auto mimo trasu)"}


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _clean_xs(xs):
    if not isinstance(xs, list) or len(xs) != N:
        raise ValueError("xs musí mít {} hodnot".format(N))
    return [None if x is None else round(max(-1.0, min(1.0, float(x))), 4) for x in xs]


class Dataset:
    def __init__(self, data_dir):
        self.dir = os.path.join(data_dir, "samples")
        self.floors_file = os.path.join(data_dir, "floors.json")
        os.makedirs(self.dir, exist_ok=True)
        self.lock = threading.Lock()
        self.samples = {}  # jméno → popisek (bez jména)
        try:
            with open(self.floors_file) as f:
                fl = json.load(f)
        except (OSError, ValueError):
            fl = {"floors": [], "current": None}
        self.floors = fl.get("floors", [])
        self.current = fl.get("current")
        for path in glob.glob(os.path.join(self.dir, "*.json")):
            try:
                with open(path) as f:
                    self.samples[os.path.basename(path)[:-5]] = json.load(f)
            except (OSError, ValueError):
                pass
        print("Dataset: {} snímků, {} podlah.".format(len(self.samples), len(self.floors)), flush=True)

    # --- podlahy ------------------------------------------------------------

    def _save_floors(self):
        _write_json(self.floors_file, {"floors": self.floors, "current": self.current})

    def _floor(self, fid):
        for f in self.floors:
            if f["id"] == fid:
                return f
        raise ValueError("neznámá podlaha")

    def current_floor(self):
        with self.lock:
            try:
                return self._floor(self.current) if self.current else None
            except ValueError:
                return None

    def floor_action(self, body):
        action = body.get("action")
        with self.lock:
            if action == "create":
                name = str(body.get("name", "")).strip()[:40]
                role = body.get("role", "train")
                if not name or role not in TARGETS:
                    raise ValueError("chybí název nebo špatná role")
                n = max([int(f["id"][1:]) for f in self.floors] + [0]) + 1
                floor = {"id": "f{}".format(n), "name": name, "role": role, "created": time.time()}
                self.floors.append(floor)
                self.current = floor["id"]
            elif action == "update":
                floor = self._floor(body.get("id"))
                if "name" in body and str(body["name"]).strip():
                    floor["name"] = str(body["name"]).strip()[:40]
                if body.get("role") in TARGETS:
                    floor["role"] = body["role"]
            elif action == "select":
                self.current = self._floor(body.get("id"))["id"]
            elif action == "delete":
                fid = self._floor(body.get("id"))["id"]
                for name in [n for n, s in self.samples.items() if s.get("floor") == fid]:
                    self._delete(name)
                self.floors = [f for f in self.floors if f["id"] != fid]
                if self.current == fid:
                    self.current = None
            else:
                raise ValueError("neznámá akce")
            self._save_floors()

    # --- snímky -------------------------------------------------------------

    def add(self, frame, cv_xs, blocked, steer, throttle, auto):
        """Uloží snímek z jízdy. Vrací jméno, nebo None, když není vybraná podlaha."""
        floor = self.current_floor()
        if floor is None:
            return None
        name = time.strftime("%Y%m%d-%H%M%S-") + "%03d" % (int(time.time() * 1000) % 1000)
        cv_xs = [None if x is None else round(float(x), 4) for x in cv_xs]
        label = {"floor": floor["id"], "t": time.time(), "xs": cv_xs, "cv_xs": cv_xs,
                 "blocked": bool(blocked), "checked": False, "steer": round(float(steer), 3),
                 "throttle": round(float(throttle), 3), "auto": bool(auto)}
        cv2.imwrite(os.path.join(self.dir, name + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        _write_json(os.path.join(self.dir, name + ".json"), label)
        with self.lock:
            self.samples[name] = label
        return name

    def image_path(self, name):
        if not NAME_RE.match(name):
            return None
        path = os.path.join(self.dir, name + ".jpg")
        return path if os.path.exists(path) else None

    def list(self, floor=None):
        with self.lock:
            out = []
            for name in sorted(self.samples):
                s = self.samples[name]
                if floor and s.get("floor") != floor:
                    continue
                d = dict(s)
                d["name"] = name
                out.append(d)
            return out

    def label(self, name, xs=None, blocked=None, checked=True):
        with self.lock:
            s = self.samples.get(name)
            if s is None or not NAME_RE.match(name):
                raise ValueError("neznámý snímek")
            if xs is not None:
                s["xs"] = _clean_xs(xs)
            if blocked is not None:
                s["blocked"] = bool(blocked)
            s["checked"] = bool(checked)
            _write_json(os.path.join(self.dir, name + ".json"), s)

    def _delete(self, name):
        self.samples.pop(name, None)
        for ext in (".jpg", ".json"):
            try:
                os.remove(os.path.join(self.dir, name + ext))
            except OSError:
                pass

    def delete(self, names):
        with self.lock:
            for name in names:
                if NAME_RE.match(name):
                    self._delete(name)

    # --- přehled ------------------------------------------------------------

    def summary(self):
        """Pro každou podlahu: kolik čeho je, kolik se chce a co ještě nasbírat."""
        with self.lock:
            stats = {}
            for f in self.floors:
                stats[f["id"]] = {"count": 0, "checked": 0, "blocked": 0,
                                  "vlevo": 0, "vpravo": 0, "stred": 0, "zadna": 0}
            for s in self.samples.values():
                st = stats.get(s.get("floor"))
                if st is None:
                    continue
                st["count"] += 1
                st["checked"] += 1 if s.get("checked") else 0
                st["blocked"] += 1 if s.get("blocked") else 0
                if not s.get("blocked"):
                    st[side_of(s["xs"])] += 1
            floors = []
            for f in self.floors:
                st = stats[f["id"]]
                tg = TARGETS[f["role"]]
                todo = []
                if st["count"] < tg["count"]:
                    todo.append("nasbírat ještě {} snímků".format(tg["count"] - st["count"]))
                for side in ("vlevo", "vpravo", "stred", "zadna"):
                    if st[side] < tg[side]:
                        todo.append("{} snímků {}".format(tg[side] - st[side], SIDE_TEXT[side]))
                if st["blocked"] < tg["blocked"]:
                    todo.append("{} snímků s překážkou před autem (drž LB)".format(tg["blocked"] - st["blocked"]))
                if st["checked"] < st["count"]:
                    todo.append("zkontrolovat {} snímků v Labelování".format(st["count"] - st["checked"]))
                parts = [min(1.0, st[k] / float(tg[k])) for k in tg]
                parts.append(st["checked"] / float(max(st["count"], tg["count"])))
                floors.append(dict(f, stats=st, targets=tg, todo=todo, done=not todo,
                                   progress=round(sum(parts) / len(parts), 3),
                                   current=f["id"] == self.current))
            n_train = sum(1 for f in floors if f["role"] == "train" and f["done"])
            n_test = sum(1 for f in floors if f["role"] == "test" and f["done"])
            overall = []
            if n_train < MIN_TRAIN_FLOORS:
                overall.append("hotové trénovací podlahy: {}/{}".format(n_train, MIN_TRAIN_FLOORS))
            if n_test < MIN_TEST_FLOORS:
                overall.append("hotové testovací podlahy: {}/{}".format(n_test, MIN_TEST_FLOORS))
            total = len(self.samples)
            checked = sum(1 for s in self.samples.values() if s.get("checked"))
            train_checked = sum(1 for s in self.samples.values() if s.get("checked")
                                and self._role(s.get("floor")) == "train")
            return {"floors": floors, "current": self.current, "total": total, "checked": checked,
                    "train_checked": train_checked, "overall_todo": overall,
                    "min_train_floors": MIN_TRAIN_FLOORS, "min_test_floors": MIN_TEST_FLOORS}

    def _role(self, fid):
        for f in self.floors:
            if f["id"] == fid:
                return f["role"]
        return None

    def index(self):
        """Celý dataset pro trénovací skript (bez obrázků – ty si stáhne zvlášť)."""
        with self.lock:
            floors = [dict(f) for f in self.floors]
        return {"floors": floors, "samples": self.list(), "n_bands": N}
