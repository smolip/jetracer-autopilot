#!/usr/bin/env python3
"""
Trénovací počítač pro JetRacer Autopilot (Mac M1 / PC s NVIDIA / cokoliv s PyTorch).

  python training/trainer.py                  # najde Jetson v síti a čeká na trénink ze stránky
  python training/trainer.py --jetson 172.20.10.2
  python training/trainer.py --offline dataset.zip --epochs 25   # bez Jetsonu, ze staženého zipu

Trénink se spouští na stránce Jetsonu (záložka Trénink). Tento skript si pak sám:
stáhne nové snímky → natrénuje LineNet → vyhodnotí (AI vs. kontrast, po podlahách)
→ vyexportuje ONNX → nahraje ho na Jetson, který si z něj udělá TensorRT engine.
Grafy a metriky pro prezentaci zůstanou v training/runs/<úloha>/.
"""
import argparse
import base64
import json
import os
import platform
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / ".trainer.json"
CACHE = HERE / "cache"
RUNS = HERE / "runs"
BEACON_PORT = 37020

try:  # Windows konzole a čeština
    sys.stdout.reconfigure(errors="replace")
except AttributeError:
    pass
try:  # Python z python.org na Macu nemá certifikáty → stahování vah ResNet18 by selhalo
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# --- spojení s Jetsonem ----------------------------------------------------------------

class Jetson:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def get(self, path, timeout=10):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return r.read()

    def post(self, path, obj=None, data=None, headers=None, timeout=15):
        body = data if data is not None else json.dumps(obj or {}).encode()
        h = {"Content-Type": "application/json" if data is None else "application/octet-stream"}
        h.update(headers or {})
        req = urllib.request.Request(self.base + path, data=body, headers=h, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode()).get("msg")
            except ValueError:
                msg = None
            raise RuntimeError(msg or "HTTP {}".format(e.code))


def listen_beacon(seconds):
    """Počká na UDP „tady jsem“ od Jetsonu (app.py ho posílá každé 2 s)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("", BEACON_PORT))
    except OSError:
        return None
    s.settimeout(0.5)
    end = time.time() + seconds
    while time.time() < end:
        try:
            msg, (ip, _) = s.recvfrom(1024)
        except socket.timeout:
            continue
        if msg.startswith(b"JETRACER "):
            try:
                info = json.loads(msg[9:].decode())
            except ValueError:
                continue
            return "{}:{}".format(ip, info.get("port", 8080))
    return None


def reachable(addr):
    try:
        Jetson("http://" + addr).get("/api/status", timeout=3)
        return True
    except Exception:  # noqa: BLE001
        return False


def find_jetson(arg):
    if arg:
        addr = arg if ":" in arg else arg + ":8080"
        if not reachable(addr):
            log("Jetson na {} neodpovídá – běží na něm aplikace a jste ve stejné síti?".format(addr))
            sys.exit(1)
        return addr
    saved = None
    if CONFIG.exists():
        saved = json.loads(CONFIG.read_text()).get("jetson")
        if saved and reachable(saved):
            return saved
    log("Hledám Jetson v síti…")
    addr = listen_beacon(8)
    if addr and reachable(addr):
        return addr
    if saved:
        log("Naposledy byl na {}, teď neodpovídá.".format(saved))
    while True:
        ip = input("Zadej IP adresu Jetsonu (např. 172.20.10.2): ").strip()
        addr = ip if ":" in ip else ip + ":8080"
        if reachable(addr):
            return addr
        log("{} neodpovídá.".format(addr))


# --- úloha -----------------------------------------------------------------------------

class Reporter:
    """Posílá průběh na Jetson (nejvýš 2× za s) a hlídá, jestli uživatel trénink nezrušil."""
    RANGES = {"sync": (0.0, 0.15), "prepare": (0.15, 0.2), "train": (0.2, 0.9), "eval": (0.9, 0.93),
              "export": (0.93, 0.95), "upload": (0.95, 0.96)}

    def __init__(self, jetson, job_id):
        self.jetson, self.job_id = jetson, job_id
        self.last, self.extra = 0, {}

    def __call__(self, phase, frac, msg, force=False, **extra):
        from linenet_train import Cancelled
        self.extra.update(extra)
        lo, hi = self.RANGES.get(phase, (0, 1))
        if not force and time.time() - self.last < 0.5 and phase != "train":
            return
        self.last = time.time()
        body = dict(self.extra, id=self.job_id, phase=phase, progress=round(lo + (hi - lo) * frac, 4), msg=msg)
        if phase == "train":
            log(msg)
        if self.jetson is None:
            return
        try:
            state = self.jetson.post("/api/train/progress", body).get("state")
        except Exception as e:  # noqa: BLE001 – výpadek Wi-Fi nesmí shodit trénink
            log("Průběh se nepodařilo poslat:", e)
            return
        if state in ("cancelled", "unknown"):
            raise Cancelled()

    def finish(self, state, msg, **extra):
        body = dict(self.extra, id=self.job_id, state=state, msg=msg, **extra)
        if self.jetson is not None:
            for _ in range(5):
                try:
                    self.jetson.post("/api/train/progress", body)
                    return
                except Exception:  # noqa: BLE001
                    time.sleep(2)


def sync_images(jetson, index, img_dir, report):
    img_dir.mkdir(parents=True, exist_ok=True)
    missing = [s["name"] for s in index["samples"] if not (img_dir / (s["name"] + ".jpg")).exists()]
    if not missing:
        report("sync", 1, "Všech {} snímků už je stažených.".format(len(index["samples"])), force=True)
        return
    done = [0]
    lock = threading.Lock()

    def fetch(name):
        data = jetson.get("/api/img/{}.jpg".format(name), timeout=30)
        tmp = img_dir / (name + ".part")
        tmp.write_bytes(data)
        tmp.replace(img_dir / (name + ".jpg"))
        with lock:
            done[0] += 1

    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(fetch, n) for n in missing]
        while not all(f.done() for f in futures):
            time.sleep(0.3)
            report("sync", done[0] / len(missing), "Stahuji nové snímky z Jetsonu: {}/{}".format(done[0], len(missing)))
        for f in futures:
            f.result()  # vyhodí chybu, pokud nějaké stažení selhalo
    report("sync", 1, "Staženo {} nových snímků.".format(len(missing)), force=True)


def run_job(jetson, job, index, img_dir, device, run_id):
    import linenet_train as lt
    report = Reporter(jetson, job["id"]) if jetson else Reporter(None, run_id)
    params = job["params"]
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        if jetson:
            sync_images(jetson, index, img_dir, report)
        report("prepare", 0, "Načítám snímky…", force=True)
        data = lt.load_dataset(index, img_dir, params.get("include_unchecked", False), report)
        report("prepare", 1, "{} snímků připraveno.".format(len(data["samples"])), force=True, samples=len(data["samples"]))
        net, history, metrics = lt.train(data, params["epochs"], report, device=device)
        report("export", 0, "Exportuji ONNX…", force=True, metrics=metrics)
        onnx_path = run_dir / "model.onnx"
        size = lt.export_onnx(net, onnx_path)
        lt.save_report(run_dir, history, metrics)
        log("Model a grafy uloženy v {}".format(run_dir))
        s = metrics["summary"]
        log("Výsledek: chyba polohy val {} / test {} (kontrast val {} / test {}), překážka F1 {}".format(
            *[("%.3f" % v if v is not None else "–") for v in
              (s["val_mae"], s["test_mae"], s["val_cv_mae"], s["test_cv_mae"], s["blocked_f1"])]))
        if not jetson:
            return
        report("upload", 0, "Nahrávám model na Jetson ({:.0f} MB)…".format(size / 1e6), force=True)
        meta = {"source": "trainer", "device": metrics["device"], "job": job["id"], "summary": s,
                "epochs": params["epochs"], "n_train": metrics["n_train"]}
        hdr = base64.b64encode(json.dumps(meta).encode()).decode()
        r = jetson.post("/api/models/upload", data=onnx_path.read_bytes(), headers={"X-Model-Meta": hdr}, timeout=300)
        report.finish("done", "Model nahrán, Jetson ho převádí do TensorRT…", phase="upload",
                      progress=0.96, model_id=r["id"], metrics=metrics)
        log("Nahráno jako {}. Jetson teď staví TensorRT engine (1–3 min) – průběh na stránce.".format(r["id"]))
    except lt.Cancelled:
        log("Trénink zrušen ze stránky.")
    except Exception as e:  # noqa: BLE001
        log("Chyba:", e)
        report.finish("error", "Chyba na trénovacím počítači: {}".format(e))
        if not jetson:
            raise


def offline(zip_path, epochs, device, include_unchecked):
    name = Path(zip_path).stem
    out = CACHE / ("offline-" + name)
    if not (out / "dataset.json").exists():
        log("Rozbaluji {}…".format(zip_path))
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out)
    index = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    run_id = "offline-" + time.strftime("%Y%m%d-%H%M%S")
    job = {"id": run_id, "params": {"epochs": epochs, "include_unchecked": include_unchecked}}
    run_job(None, job, index, out / "samples", device, run_id)
    log("Hotovo. Model {} nahraj na stránce Jetsonu (Trénink → Nahrát .onnx ručně).".format(RUNS / run_id / "model.onnx"))


def main():
    p = argparse.ArgumentParser(description="Trénovací počítač pro JetRacer Autopilot")
    p.add_argument("--jetson", help="IP (nebo IP:port) Jetsonu; jinak se najde sám")
    p.add_argument("--device", help="cuda / mps / cpu (jinak automaticky)")
    p.add_argument("--offline", metavar="ZIP", help="trénovat ze staženého datasetu bez spojení s Jetsonem")
    p.add_argument("--epochs", type=int, default=25, help="jen pro --offline")
    p.add_argument("--include-unchecked", action="store_true", help="jen pro --offline")
    p.add_argument("--no-browser", action="store_true", help="neotvírat stránku Jetsonu")
    args = p.parse_args()

    sys.path.insert(0, str(HERE))
    missing = []
    for mod, pkg in (("torch", "torch"), ("torchvision", "torchvision"), ("cv2", "opencv-python-headless"),
                     ("numpy", "numpy"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("matplotlib", "matplotlib")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:  # zjistit hned, ne až po půlhodině tréninku při exportu
        log("Chybí balíčky: {}. Nainstaluj je:".format(", ".join(missing)))
        log("  {} -m pip install -r {}".format(sys.executable, HERE / "requirements.txt"))
        sys.exit(1)
    import torch
    import linenet_train as lt
    dev = lt.pick_device(args.device)
    device = lt.device_label(dev)
    log("Trénovací zařízení: {} · PyTorch {}".format(device, torch.__version__))

    if args.offline:
        offline(args.offline, args.epochs, args.device, args.include_unchecked)
        return

    addr = find_jetson(args.jetson)
    CONFIG.write_text(json.dumps({"jetson": addr}))
    jetson = Jetson("http://" + addr)
    url = "http://{}/#trenink".format(addr)
    log("Připojeno k Jetsonu {}. Trénink spusť na stránce {}".format(addr, url))
    if not args.no_browser:
        webbrowser.open(url)
    hello = {"device": device, "host": platform.node(), "torch": torch.__version__}
    offline_since = None
    while True:
        try:
            job = jetson.post("/api/trainer/hello", hello, timeout=5).get("job")
            if offline_since:
                log("Jetson zase odpovídá.")
                offline_since = None
        except Exception:  # noqa: BLE001
            if not offline_since:
                offline_since = time.time()
                log("Jetson neodpovídá, zkouším dál…")
            time.sleep(3)
            continue
        if job and job["state"] == "queued":
            log("Nová úloha {}: {} epoch.".format(job["id"], job["params"]["epochs"]))
            index = json.loads(jetson.get("/api/dataset", timeout=30).decode())
            img_dir = CACHE / addr.split(":")[0].replace(".", "_") / "samples"
            stop = threading.Event()

            def keepalive():  # během tréninku pořád hlásit „jsem tu“
                while not stop.wait(3):
                    try:
                        jetson.post("/api/trainer/hello", hello, timeout=5)
                    except Exception:  # noqa: BLE001
                        pass
            t = threading.Thread(target=keepalive, daemon=True)
            t.start()
            try:
                run_job(jetson, job, index, img_dir, args.device, job["id"])
            finally:
                stop.set()
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nKonec.")
