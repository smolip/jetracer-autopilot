"""
Natrénované modely na Jetsonu: příjem ONNX z trénovacího počítače, převod na
TensorRT engine (trtexec, FP16) a výběr aktivního modelu.

data/models/<id>/model.onnx   z PC/Macu
data/models/<id>/model.engine postaveno tady (engine je vázaný na konkrétní GPU a verzi TensorRT)
data/models/<id>/meta.json    metriky z tréninku, stav převodu, latence
data/models/active.json       {"linenet": "<id>"}
"""
import json
import os
import re
import shutil
import subprocess
import threading
import time

TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
ID_RE = re.compile(r"^m[0-9-]+$")
KINDS = ("linenet",)


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


class ModelStore:
    def __init__(self, data_dir):
        self.dir = os.path.join(data_dir, "models")
        os.makedirs(self.dir, exist_ok=True)
        self.active_file = os.path.join(self.dir, "active.json")
        self.lock = threading.Lock()
        self.build_lock = threading.Lock()
        self.version = 0  # zvýší se při změně aktivního modelu → detektor se přenačte
        # převod přerušený restartem aplikace
        for m in self.list():
            if m.get("state") == "building":
                self._update(m["id"], state="error", error="Převod přerušen restartem – spusť znovu.")

    def _path(self, mid, name):
        return os.path.join(self.dir, mid, name)

    def _meta(self, mid):
        with open(self._path(mid, "meta.json")) as f:
            return json.load(f)

    def _update(self, mid, **kw):
        with self.lock:
            meta = self._meta(mid)
            meta.update(kw)
            _write_json(self._path(mid, "meta.json"), meta)
            return meta

    def active(self):
        try:
            with open(self.active_file) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def list(self):
        out = []
        active = self.active()
        for mid in sorted(os.listdir(self.dir), reverse=True):
            if not ID_RE.match(mid):
                continue
            try:
                meta = self._meta(mid)
            except (OSError, ValueError):
                continue
            meta["active"] = active.get(meta.get("kind")) == mid
            out.append(meta)
        return out

    def add_onnx(self, data, meta):
        """Uloží ONNX z trénovacího počítače a na pozadí ho převede na TensorRT."""
        # ONNX je protobuf, který začíná polem ir_version (bajt 0x08)
        if len(data) < 1000 or data[0:1] != b"\x08":
            raise ValueError("soubor nevypadá jako ONNX model")
        kind = meta.get("kind", "linenet")
        if kind not in KINDS:
            raise ValueError("neznámý druh modelu")
        mid = "m" + time.strftime("%Y%m%d-%H%M%S")
        while os.path.exists(os.path.join(self.dir, mid)):
            mid += "-1"
        os.makedirs(os.path.join(self.dir, mid))
        with open(self._path(mid, "model.onnx"), "wb") as f:
            f.write(data)
        meta = dict(meta, id=mid, kind=kind, created=time.time(), state="building",
                    msg="Čeká na převod do TensorRT…")
        _write_json(self._path(mid, "meta.json"), meta)
        threading.Thread(target=self._build, args=(mid,), daemon=True).start()
        return mid

    def _build(self, mid):
        with self.build_lock:  # jeden převod naráz, Nano má málo paměti
            self._update(mid, state="building", msg="Převádím do TensorRT FP16 (1–3 min)…", build_started=time.time())
            cmd = [TRTEXEC, "--onnx=" + self._path(mid, "model.onnx"),
                   "--saveEngine=" + self._path(mid, "model.engine"),
                   "--explicitBatch", "--fp16", "--workspace=256"]
            try:
                with open(self._path(mid, "build.log"), "w") as log:
                    code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
                with open(self._path(mid, "build.log")) as log:
                    text = log.read()
            except OSError as e:
                code, text = -1, str(e)
            if code != 0 or not os.path.exists(self._path(mid, "model.engine")):
                tail = [l for l in text.splitlines() if "ERROR" in l or "Error" in l][-3:]
                self._update(mid, state="error", msg="Převod selhal: " + (" | ".join(tail) or "viz build.log"))
                print("Převod modelu {} selhal.".format(mid), flush=True)
                return
            # latence z benchmarku trtexec („GPU Compute … mean: 1.23 ms“)
            lat = None
            m = re.findall(r"GPU Compute.*?mean: ([0-9.]+) ms", text, re.S)
            if m:
                lat = float(m[-1])
            meta = self._update(mid, state="ready", msg="Připraveno.", latency_ms=lat,
                                build_s=round(time.time() - self._meta(mid)["build_started"]))
            print("Model {} převeden (latence {} ms).".format(mid, lat), flush=True)
            if not self.active().get(meta["kind"]):
                self.activate(mid)  # první model se rovnou použije

    def activate(self, mid):
        if not ID_RE.match(mid):
            raise ValueError("špatné id")
        meta = self._meta(mid)
        if meta.get("state") != "ready":
            raise ValueError("model ještě není převedený")
        with self.lock:
            active = self.active()
            active[meta["kind"]] = mid
            _write_json(self.active_file, active)
            self.version += 1

    def delete(self, mid):
        if not ID_RE.match(mid):
            raise ValueError("špatné id")
        with self.lock:
            active = self.active()
            for kind, aid in list(active.items()):
                if aid == mid:
                    del active[kind]
                    self.version += 1
            _write_json(self.active_file, active)
            shutil.rmtree(os.path.join(self.dir, mid), ignore_errors=True)

    def active_engine(self, kind):
        """(id, cesta k engine) aktivního modelu, nebo (None, None)."""
        mid = self.active().get(kind)
        if not mid:
            return None, None
        path = self._path(mid, "model.engine")
        return (mid, path) if os.path.exists(path) else (None, None)
