"""
LineNet na Jetsonu: načte aktivní TensorRT model (na pozadí – import torch a
TensorRT trvá ~15 s) a pro snímek vrací polohu čáry v pásech a pravděpodobnost překážky.
"""
import threading
import time

import linenet_spec as spec
from trt_runner import TrtRunner


class LineNet:
    def __init__(self, models):
        self.models = models
        self.runner = None
        self.model_id = None
        self.loaded_version = None
        self.loading = False
        self.error = None
        self.ms = None  # jak dlouho trval poslední výpočet (vč. přenosu)
        self.lock = threading.Lock()

    def available(self):
        return self.models.active_engine("linenet")[0] is not None

    def ensure_loaded(self):
        """Spustí (pře)načtení, když se aktivní model změnil (každá změna zvýší models.version)."""
        if self.loading or self.loaded_version == self.models.version:
            return
        self.loaded_version = self.models.version
        mid, path = self.models.active_engine("linenet")
        if mid is None:
            with self.lock:
                self.runner, self.model_id = None, None
            return
        if mid == self.model_id and self.runner is not None:
            return
        self.loading = True
        threading.Thread(target=self._load, args=(mid, path), daemon=True).start()

    def _load(self, mid, path):
        try:
            runner = TrtRunner(path)
            runner(**{spec.INPUT_NAME: spec.to_input(_blank())})  # zahřátí
            with self.lock:
                self.runner, self.model_id = runner, mid
                self.error = None
            print("LineNet {} načten.".format(mid), flush=True)
        except Exception as e:  # noqa: BLE001 – chybu ukážeme na stránce
            self.error = "Model se nepodařilo načíst: {}".format(e)
            print(self.error, flush=True)
        finally:
            self.loading = False

    def ready(self):
        return self.runner is not None

    def predict(self, frame):
        """→ (xs: N× x nebo None, presence: N× p, blocked: p)."""
        t0 = time.time()
        with self.lock:
            if self.runner is None:
                return [None] * spec.N, [0.0] * spec.N, 0.0
            out = self.runner(**{spec.INPUT_NAME: spec.to_input(frame)})[spec.OUTPUT_NAME]
        self.ms = (time.time() - t0) * 1000
        return spec.decode(out)

    def status(self):
        return {"available": self.available(), "ready": self.ready(), "loading": self.loading,
                "error": self.error, "model": self.model_id,
                "ms": None if self.ms is None else round(self.ms, 1)}


def _blank():
    import numpy as np
    return np.zeros((360, 640, 3), np.uint8)
