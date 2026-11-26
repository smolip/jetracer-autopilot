# Trénink na Macu / PC

Jetson Nano síť jen spouští (TensorRT). Trénuje se tady, na počítači s grafikou.

## Instalace (jednou)

**Mac (M1/M2…)**
```bash
cd jetracer-autopilot
python3 -m venv .venv
.venv/bin/pip install -r training/requirements.txt
```

**Windows s NVIDIA (RTX 3060)** – v PowerShellu:
```powershell
cd jetracer-autopilot
py -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r training\requirements.txt
```
Kontrola, že PyTorch vidí grafiku: `.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"` → `True`.

## Trénink

1. Počítač musí být ve stejné síti jako Jetson (např. hotspot z telefonu).
2. Spusť:
   ```bash
   .venv/bin/python training/trainer.py          # Mac
   .venv\Scripts\python training\trainer.py      # Windows
   ```
   Jetson se najde sám (když ne: `--jetson 172.20.10.2`) a otevře se jeho stránka.
3. Na stránce v záložce **Trénink** klikni **Spustit trénink**. Průběh, grafy a výsledky
   uvidíš tam. Na konci se model sám nahraje na Jetson a převede do TensorRT.

Snímky se stahují jen poprvé (pak jen nové) do `training/cache/`.
Grafy a metriky pro prezentaci: `training/runs/<úloha>/` (`loss.png`, `ai_vs_cv.png`, `metrics.json`).

## Bez spojení s Jetsonem

Na stránce Data stáhni dataset (.zip), přenes ho na PC a:
```bash
python training/trainer.py --offline jetracer-dataset-….zip --epochs 25
```
Vzniklý `training/runs/offline-…/model.onnx` nahraj na stránce Trénink → *Nahrát .onnx ručně*.
