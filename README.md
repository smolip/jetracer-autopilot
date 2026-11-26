# JetRacer Autopilot

Semestrální práce UAI/682. Autonomní jízda Waveshare JetRaceru (Jetson Nano) po čáře
s neuronovými sítěmi pro rozpoznání trasy, překážek a dopravních značek.
Plán práce: [PLAN.md](PLAN.md).

## Jak to funguje
```
 PC / Mac (prohlížeč + Xbox ovladač)        Jetson Nano (jetson/app.py, :8080)         Mac / PC s GPU (training/trainer.py)
 ┌───────────────────────────────┐  HTTP   ┌──────────────────────────────────┐ HTTP  ┌──────────────────────────────────┐
 │ Jízda · Data · Labelování ·   │ ──────► │ kamera → CV / LineNet (TensorRT) │ ◄───► │ stáhne snímky → trénuje ResNet18 │
 │ Trénink (průběh, grafy)       │ ◄────── │ řízení, sběr dat, modely         │       │ → metriky → ONNX → nahraje zpět  │
 └───────────────────────────────┘         └──────────────────────────────────┘       └──────────────────────────────────┘
```
- **Jízda** – Xbox ovladač připojený k počítači s prohlížečem, živý obraz, autopilot (kontrast nebo AI), nahrávání dat.
- **Data** – podlahy (trénovací / testovací) a kolik čeho ještě nasbírat.
- **Labelování** – kontrola a oprava popisků (poloha čáry, překážka), potvrzení celé stránky naráz.
- **Trénink** – spuštění tréninku na připojeném Macu/PC, průběh, grafy, srovnání AI vs. kontrast, správa modelů.

## Hardware
- Waveshare JetRacer, Jetson Nano 4 GB, JetPack 4.5.1 (Python 3.6, TensorRT 7.1)
- CSI kamera IMX219
- Xbox ovladač připojený k PC (Gamepad API v prohlížeči)

## Spuštění
**Jetson** – aplikace běží jako služba `jetracer-autopilot` (spustí se po zapnutí). Ručně:
```bash
python3 ~/jetracer-autopilot/jetson/app.py
```
Pak v prohlížeči `http://<IP Jetsonu>:8080`.

**Trénink** – viz [training/README.md](training/README.md):
```bash
python training/trainer.py
```

**Vývoj bez auta** – falešná kamera a motor:
```bash
python jetson/app.py --sim --port 8090
```

**Nasazení na Jetson** z repa: `tools/deploy.sh <IP>`.

## Struktura
```
jetson/              běží na autě
  app.py             vstupní bod – spojí všechno dohromady
  drive.py           povely z ovladače, autopilot, nahrávání, watchdog
  line_follower.py   detekce čáry kontrastem (baseline) + PD regulátor + zastavení před překážkou
  linenet.py         LineNet na Jetsonu (TensorRT engine)
  dataset.py         podlahy, snímky, popisky, přehled co chybí
  models.py          příjem ONNX, převod trtexec → TensorRT, aktivní model
  train_link.py      spojení s trénovacím počítačem
  web_server.py      HTTP API + MJPEG stream
  web/               rozhraní (HTML/CSS/JS, bez závislostí)
  xbox_drive.py      ovladač připojený přímo k Jetsonu (záloha)
shared/linenet_spec.py  vstup/výstup sítě – společné pro Jetson i trénink
training/            trénink na Macu / PC (PyTorch)
tools/deploy.sh      nahrání kódu na Jetson
systemd/             služba pro Jetson
data/                (na Jetsonu, mimo git) snímky, popisky, modely
```
