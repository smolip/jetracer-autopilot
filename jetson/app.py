#!/usr/bin/env python3
"""
JetRacer Autopilot – celá aplikace na Jetsonu v jednom procesu.

  python3 jetson/app.py            # na Jetsonu (spouští ho i služba jetracer-autopilot)
  python3 jetson/app.py --sim      # na PC/Macu bez auta: falešná kamera a motor (vývoj UI)

Pak v prohlížeči http://<IP Jetsonu>:8080 – záložky Jízda, Data, Labelování, Trénink.
Xbox ovladač se připojuje k počítači s prohlížečem (Gamepad API), ne k Jetsonu.

Trénink běží na Macu / PC s GPU: python training/trainer.py (Jetson si najde sám).
"""
import argparse
import json
import os
import signal
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "shared"))

from camera import Camera, SimCamera  # noqa: E402
from dataset import Dataset  # noqa: E402
from drive import Drive  # noqa: E402
from linenet import LineNet  # noqa: E402
from linenet_spec import BANDS  # noqa: E402
from models import ModelStore  # noqa: E402
from train_link import TrainLink  # noqa: E402
from web_server import Server, make_handler  # noqa: E402

BEACON_PORT = 37020  # UDP – podle tohohle trénovací počítač Jetson najde


class SimCar:
    """Náhrada NvidiaRacecar pro --sim."""
    steering = 0.0
    throttle = 0.0
    steering_offset = 0.0


class App:
    pass


def beacon(port):
    """Každé 2 s rozešle do sítě „tady jsem“ (UDP broadcast)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    msg = ("JETRACER " + json.dumps({"port": port, "name": socket.gethostname()})).encode()
    while True:
        try:
            s.sendto(msg, ("255.255.255.255", BEACON_PORT))
        except OSError:
            pass  # síť zrovna není
        time.sleep(2)


def main():
    p = argparse.ArgumentParser(description="JetRacer Autopilot")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--data", default=os.path.join(ROOT, "data"), help="složka s daty a modely")
    p.add_argument("--max-throttle", type=float, default=1.0, help="strop plynu 0-1")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--quality", type=int, default=70, help="kvalita JPEG streamu 1-100")
    p.add_argument("--flip", type=int, default=0, help="otočení obrazu: 0 = nic, 2 = o 180°")
    p.add_argument("--sim", action="store_true", help="bez auta a kamery (vývoj na PC)")
    args = p.parse_args()

    if args.sim:
        car = SimCar()
    else:
        from jetracer.nvidia_racecar import NvidiaRacecar
        car = NvidiaRacecar()

    app = App()
    app.bands = BANDS
    app.dataset = Dataset(args.data)
    app.models = ModelStore(args.data)
    app.link = TrainLink(args.data)
    linenet = LineNet(app.models)
    app.drive = Drive(car, max(0.0, min(1.0, args.max_throttle)), app.dataset, linenet)
    app.drive.stop()
    cam_cls = SimCamera if args.sim else Camera
    app.camera = cam_cls(args.width, args.height, args.fps, args.quality, args.flip,
                         process=app.drive.process,
                         needed=lambda: app.drive.auto or app.drive.recording)
    threading.Thread(target=app.drive.watchdog, daemon=True).start()

    def camera_broken():
        print("Kamera se opakovaně nedá otevřít – restartuji aplikaci (systemd restartuje i nvargus-daemon).",
              flush=True)
        app.drive.stop()
        os._exit(1)
    if not args.sim:
        app.camera.on_broken = camera_broken

    # systemctl stop/restart posílá SIGTERM – ukončit se stejně jako po Ctrl+C (uvolnit kameru)
    def on_term(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    # AI model načíst hned (~30 s), ne až při zapnutí AI za jízdy – import torch na tu dobu
    # zpomalí celý server a watchdog by auto zastavil
    linenet.ensure_loaded()
    threading.Thread(target=beacon, args=(args.port,), daemon=True).start()

    server = Server(("0.0.0.0", args.port), make_handler(app))
    print("Běží na http://0.0.0.0:{} – otevři v prohlížeči na PC{}".format(
        args.port, " (SIMULACE)" if args.sim else ""), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.drive.stop()
        app.camera.close()
        print("\nKonec, auto zastaveno, kamera uvolněna.", flush=True)


if __name__ == "__main__":
    main()
