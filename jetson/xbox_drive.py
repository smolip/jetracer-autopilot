#!/usr/bin/env python3
"""
JetRacer – ovládání Xbox ovladačem (USB nebo Bluetooth).

Ovládání:
  Levá páčka doleva/doprava ... zatáčení
  RT (pravý trigger)        ... plyn vpřed
  LT (levý trigger)         ... couvání
  Pravá páčka nahoru/dolů   ... plyn alternativně (vpřed / vzad)
  A ... přepnutí rychlosti (25 % / 50 % / 75 % / 100 %)
  B ... STOP / odemknout (zamkne motor, další stisk odemkne)
  D-pad doleva/doprava ... dorovnání (trim) zatáčení, když auto netáhne rovně
  Ctrl+C ... konec

Spuštění:
  python3 xbox_drive.py            # jízda
  python3 xbox_drive.py --debug    # vypisuje čísla os/tlačítek z ovladače
"""
import argparse
import array
import fcntl
import os
import select
import struct
import time

from jetracer.nvidia_racecar import NvidiaRacecar

# --- Joystick API (linux/joystick.h) ---------------------------------------
JS_EVENT_FMT = "IhBB"
JS_EVENT_SIZE = struct.calcsize(JS_EVENT_FMT)
JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80
JSIOCGAXES = 0x80016A11
JSIOCGBUTTONS = 0x80016A12


def jsiocgname(length):
    return 0x80006A13 + (length << 16)


SPEED_LEVELS = [0.25, 0.5, 0.75, 1.0]

# Čísla os se liší podle toho, jestli je ovladač připojený přes USB (ovladač xpad)
# nebo přes Bluetooth (hid-generic).
PROFILES = {
    "usb": {"steer": 0, "lt": 2, "rt": 5, "ry": 4, "dpad_x": 6, "a": 0, "b": 1},
    "bluetooth": {"steer": 0, "lt": 5, "rt": 4, "ry": 3, "dpad_x": 6, "a": 0, "b": 1},
}


class Joystick:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        buf = array.array("B", [0])
        fcntl.ioctl(self.fd, JSIOCGAXES, buf)
        n_axes = buf[0]
        fcntl.ioctl(self.fd, JSIOCGBUTTONS, buf)
        n_buttons = buf[0]
        name = array.array("B", [0] * 128)
        fcntl.ioctl(self.fd, jsiocgname(128), name)
        self.name = name.tobytes().split(b"\0", 1)[0].decode(errors="replace")
        self.bus = self._bus(path)
        self.axes = [0.0] * n_axes
        self.buttons = [0] * n_buttons

    @staticmethod
    def _bus(path):
        try:
            sys_path = "/sys/class/input/{}/device/id/bustype".format(os.path.basename(path))
            with open(sys_path) as f:
                return "bluetooth" if int(f.read(), 16) == 0x05 else "usb"
        except (OSError, ValueError):
            return "usb"

    def read_events(self, timeout):
        """Aktualizuje osy a vrací nově stisknutá tlačítka. Při odpojení vyhodí OSError."""
        pressed = []
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return pressed
        while True:
            try:
                data = os.read(self.fd, JS_EVENT_SIZE * 32)
            except BlockingIOError:
                break
            if not data:
                raise OSError("ovladač odpojen")
            for i in range(0, len(data) - JS_EVENT_SIZE + 1, JS_EVENT_SIZE):
                _, value, etype, number = struct.unpack(JS_EVENT_FMT, data[i:i + JS_EVENT_SIZE])
                init = etype & JS_EVENT_INIT
                etype &= ~JS_EVENT_INIT
                if etype == JS_EVENT_AXIS and number < len(self.axes):
                    self.axes[number] = value / 32767.0
                elif etype == JS_EVENT_BUTTON and number < len(self.buttons):
                    self.buttons[number] = value
                    if value and not init:
                        pressed.append(number)
        return pressed

    def axis(self, n):
        return self.axes[n] if n < len(self.axes) else 0.0

    def close(self):
        os.close(self.fd)


def deadzone(v, dz):
    if abs(v) < dz:
        return 0.0
    sign = 1.0 if v > 0 else -1.0
    return sign * (abs(v) - dz) / (1.0 - dz)


def wait_for_joystick(path):
    announced = False
    while not os.path.exists(path):
        if not announced:
            print("Čekám na ovladač ({}) ...".format(path), flush=True)
            announced = True
        time.sleep(1)
    time.sleep(0.5)  # nechat udev nastavit práva


def main():
    p = argparse.ArgumentParser(description="JetRacer + Xbox ovladač")
    p.add_argument("--device", default="/dev/input/js0")
    p.add_argument("--profile", choices=["auto", "usb", "bluetooth"], default="auto",
                   help="mapování os (auto = podle způsobu připojení)")
    p.add_argument("--speed", type=int, default=0, help="počáteční stupeň rychlosti 0-3")
    p.add_argument("--steering-gain", type=float, default=-0.65)
    p.add_argument("--steering-offset", type=float, default=0.0)
    p.add_argument("--invert-steering", action="store_true")
    p.add_argument("--invert-throttle", action="store_true")
    p.add_argument("--deadzone", type=float, default=0.1)
    p.add_argument("--debug", action="store_true", help="vypisovat hodnoty os a tlačítek")
    args = p.parse_args()

    car = NvidiaRacecar()
    car.steering_gain = args.steering_gain
    car.steering_offset = args.steering_offset
    car.throttle = 0
    car.steering = 0

    speed_idx = max(0, min(len(SPEED_LEVELS) - 1, args.speed))
    locked = False

    def stop():
        car.throttle = 0
        car.steering = 0

    try:
        while True:
            wait_for_joystick(args.device)
            try:
                js = Joystick(args.device)
            except OSError as e:
                print("Nelze otevřít ovladač: {}".format(e))
                time.sleep(1)
                continue
            profile_name = js.bus if args.profile == "auto" else args.profile
            m = PROFILES[profile_name]
            print("Připojeno: {} [{}] ({} os, {} tlačítek)".format(
                js.name, profile_name, len(js.axes), len(js.buttons)))
            print("Rychlost {:.0f} %".format(SPEED_LEVELS[speed_idx] * 100), flush=True)

            # Osy začnou platit až poté, co jsou poprvé vidět v klidové poloze
            # (triggery -1, páčky uprostřed). Přes Bluetooth hlásí ovladač do prvního
            # pohybu všechny osy -1, což by jinak znamenalo plný plyn.
            armed = {"lt": False, "rt": False, "steer": False, "ry": False}
            last_dpad = 0
            last_debug = 0.0
            try:
                while True:
                    pressed = js.read_events(timeout=0.05)
                    for b in pressed:
                        if args.debug:
                            print("tlačítko {}".format(b))
                        if b == m["b"]:
                            locked = not locked
                            print("STOP – motor zamčený" if locked else "Odemčeno", flush=True)
                        elif b == m["a"]:
                            speed_idx = (speed_idx + 1) % len(SPEED_LEVELS)
                            print("Rychlost {:.0f} %".format(SPEED_LEVELS[speed_idx] * 100), flush=True)

                    dpad = js.axis(m["dpad_x"])
                    dpad = 1 if dpad > 0.5 else (-1 if dpad < -0.5 else 0)
                    if dpad != last_dpad and dpad != 0:
                        car.steering_offset = round(car.steering_offset + 0.02 * dpad, 3)
                        print("Trim zatáčení: {:+.2f}".format(car.steering_offset), flush=True)
                    last_dpad = dpad

                    if args.debug and time.time() - last_debug > 0.3:
                        last_debug = time.time()
                        print("osy: " + " ".join("{}:{:+.2f}".format(i, a) for i, a in enumerate(js.axes)), flush=True)

                    if locked:
                        stop()
                        continue

                    triggers = {}
                    for t in ("lt", "rt"):
                        v = js.axis(m[t])
                        if v < -0.9:
                            armed[t] = True
                        triggers[t] = (v + 1.0) / 2.0 if armed[t] else 0.0
                    sticks = {}
                    for s in ("steer", "ry"):
                        v = js.axis(m[s])
                        if abs(v) < 0.3:
                            armed[s] = True
                        sticks[s] = v if armed[s] else 0.0
                    throttle = deadzone(triggers["rt"], args.deadzone) - deadzone(triggers["lt"], args.deadzone)
                    stick = -deadzone(sticks["ry"], args.deadzone)
                    if abs(stick) > abs(throttle):
                        throttle = stick
                    if args.invert_throttle:
                        throttle = -throttle

                    steering = -deadzone(sticks["steer"], args.deadzone)
                    if args.invert_steering:
                        steering = -steering

                    car.steering = steering
                    car.throttle = throttle * SPEED_LEVELS[speed_idx]
            except OSError:
                stop()
                print("Ovladač odpojen – auto zastaveno.", flush=True)
                try:
                    js.close()
                except OSError:
                    pass
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        stop()
        print("\nKonec, auto zastaveno.")


if __name__ == "__main__":
    main()
