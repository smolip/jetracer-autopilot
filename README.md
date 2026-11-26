# JetRacer Autopilot

Semestrální práce UAI/682. Autonomní jízda Waveshare JetRaceru (Jetson Nano) po čáře
s neuronovými sítěmi pro rozpoznání trasy, překážek a dopravních značek.
Plán práce: [PLAN.md](PLAN.md).

## Hardware
- Waveshare JetRacer, Jetson Nano 4 GB, JetPack 4.5.1 (Python 3.6)
- CSI kamera IMX219
- Xbox ovladač připojený k PC (čte ho webová stránka přes Gamepad API)

## Struktura
```
jetson/            kód běžící na autě
  racer_server.py  web server :8080 – ovládání, MJPEG stream, režimy jízdy
  line_follower.py klasická detekce čáry (black-hat kontrast) + PD regulátor
  line_ai.py       neuronová síť pro polohu čáry (dataset, inference)
  xbox_drive.py    přímé ovládání ovladačem připojeným k Jetsonu
  web/             HTML stránky (řízení, labelování dat)
  vendor/          upravené soubory knihovny jetracer
training/          trénink sítí na PC (GPU)
tools/             nasazení a synchronizace dat
systemd/           služby pro Jetson
```

## Spuštění na Jetsonu
```bash
python3 jetson/racer_server.py
# pak v prohlížeči http://<ip-jetsonu>:8080
```
