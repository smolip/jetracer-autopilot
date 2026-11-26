"""
Propojení s trénovacím počítačem (Mac / PC s GPU).

Na trénovacím počítači běží training/trainer.py. Každé ~2 s se ozve Jetsonu
(POST /api/trainer/hello) – tím se ví, že je připojený, a zároveň si vyzvedne
zadanou úlohu. Během tréninku posílá průběh (/api/train/progress), na konci nahraje
ONNX model (/api/models/upload) a Jetson ho převede do TensorRT.

Úlohu zadává uživatel na stránce Trénink. Stav úlohy se ukládá do data/train_job.json.
"""
import json
import os
import threading
import time

TRAINER_TIMEOUT_S = 8.0


class TrainLink:
    def __init__(self, data_dir):
        self.file = os.path.join(data_dir, "train_job.json")
        self.lock = threading.Lock()
        self.trainer = None  # {"device": …, "host": …, "seen": t}
        try:
            with open(self.file) as f:
                self.job = json.load(f)
        except (OSError, ValueError):
            self.job = None
        if self.job and self.job.get("state") in ("queued", "running"):
            self.job["state"] = "error"
            self.job["msg"] = "Přerušeno restartem Jetsonu."

    def _save(self):
        tmp = self.file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.job, f)
        os.replace(tmp, self.file)

    def trainer_online(self):
        return self.trainer is not None and time.time() - self.trainer["seen"] < TRAINER_TIMEOUT_S

    def hello(self, info):
        """Trénovací počítač se ozval → vrátí úlohu, kterou má dělat (nebo None)."""
        with self.lock:
            self.trainer = {"device": str(info.get("device", "?"))[:80],
                            "host": str(info.get("host", "?"))[:80],
                            "torch": str(info.get("torch", ""))[:20], "seen": time.time()}
            job = self.job
            if job and job["state"] == "running" and time.time() - job.get("updated", 0) > 60:
                job["state"], job["msg"] = "error", "Trénovací počítač přestal posílat průběh."
                self._save()
            if job and job["state"] in ("queued", "running"):
                return job
            return None

    def start(self, params):
        with self.lock:
            if self.job and self.job["state"] in ("queued", "running"):
                raise ValueError("Trénink už běží.")
            if not self.trainer_online():
                raise ValueError("Trénovací počítač není připojený – spusť na něm training/trainer.py.")
            epochs = int(max(1, min(100, int(params.get("epochs", 25)))))
            self.job = {"id": "j" + time.strftime("%Y%m%d-%H%M%S"), "state": "queued",
                        "params": {"epochs": epochs, "include_unchecked": bool(params.get("include_unchecked"))},
                        "phase": "queued", "progress": 0.0, "msg": "Čeká na trénovací počítač…",
                        "history": [], "created": time.time(), "updated": time.time(),
                        "trainer": dict(self.trainer)}
            self._save()
            return self.job

    def cancel(self):
        with self.lock:
            if self.job and self.job["state"] in ("queued", "running"):
                self.job["state"], self.job["msg"] = "cancelled", "Zrušeno."
                self._save()

    def progress(self, body):
        """Průběh od trénovacího počítače. Vrací stav úlohy (trainer z něj pozná zrušení)."""
        with self.lock:
            job = self.job
            if not job or job["id"] != body.get("id"):
                return "unknown"
            if job["state"] in ("cancelled", "error", "done"):
                return job["state"]
            for k in ("phase", "progress", "msg", "history", "metrics", "eta_s", "model_id", "samples"):
                if k in body:
                    job[k] = body[k]
            state = body.get("state", "running")
            job["state"] = state if state in ("running", "done", "error") else "running"
            job["updated"] = time.time()
            self._save()
            return job["state"]

    def status(self):
        with self.lock:
            t = dict(self.trainer) if self.trainer else None
            if t:
                t["online"] = self.trainer_online()
                t["ago"] = round(time.time() - t["seen"], 1)
            return {"trainer": t, "job": self.job}
