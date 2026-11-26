# Plán semestrální práce UAI/682 – autonomní JetRacer

Termín: cca 2 týdny. Dvojice, jeden společný PC.

## Cíl
Auto jezdí samo po trase z tmavého kabelu na **libovolné podlaze**, zastaví před
**jakoukoliv překážkou** na trase a reaguje na **dopravní značky**. Ruční řízení
Xbox ovladačem zůstává (sběr dat, záchrana). Klasické CV (kontrast) slouží jako
baseline, se kterou neuronové sítě porovnáváme.

## Neuronové sítě
| # | Síť | Úloha | Trénink | Na Jetsonu |
|---|-----|-------|---------|-----------|
| 1 | **LineNet** – ResNet18 (předtrénovaná ImageNet), 2 hlavy | a) poloha čáry v 5 pásech + jestli tam je, b) *volno / blokováno* (obecná překážka) | RTX 3060 / M1 Pro (PyTorch) | ONNX → TensorRT FP16 |
| 2 | **SignNet** – YOLOv8n (předtrénovaná COCO) | detekce značek: STOP, omezení rychlosti, konec omezení | RTX 3060 (ultralytics) | ONNX → TensorRT FP16 (záloha: SSD-MobileNet přes jetson-inference) |

Proč takhle:
- **Překážky „na cokoliv“** – detektor umí jen třídy, které viděl. Klasifikace
  *volno/blokováno* (jako JetBot collision avoidance) se učí „na trase před autem je
  něco, co není podlaha ani čára“ a generalizuje na nové předměty, pokud trénujeme
  s 10–20 různými věcmi (krabice, hrnek, boty, láhev, kostky…). Sdílí páteř s LineNet → na Nanu skoro zadarmo.
- **Libovolná podlaha** – data z více podlah (min. 3–4), silná augmentace (barva, jas,
  rozmazání, stíny). Jedna podlaha zůstane jen pro test → metrika generalizace.
- **Značky** – vytištěné a nalepené na stojánku, velmi dobře se učí i z ~200–300 fotek.

## Rozhodovací logika (stavový automat)
`JÍZDA → (značka omezení) POMALU → (STOP) STOP 3 s → JÍZDA`,
`blokováno → STOP, dokud není volno`, `čára ztracena → hledání (už existuje)`.

## Metriky (slide „Shrnutí a metriky“)
- LineNet: MAE polohy čáry, přesnost detekce přítomnosti čáry, accuracy/F1 volno/blokováno – zvlášť na **neviděné podlaze**.
- SignNet: mAP@0.5, precision/recall po třídách.
- Jízda: CV vs. AI – počet kol bez vyjetí na různých podlahách, % zachycených překážek, FPS / latence na Jetsonu.

## Harmonogram
| Dny | Práce |
|-----|-------|
| 1 | Repo, úprava struktury, deploy skript, nasazení na Jetson beze změny chování |
| 2–3 | Nahrávání dat při jízdě s Xboxem (snímek + řízení + tlačítko „blokováno“), sync na PC, sběr na více podlahách |
| 3–4 | Labelování čáry (předvyplnění z CV + ruční oprava na webu), trénink LineNet na PC, export ONNX→TRT |
| 5 | Nasazení LineNet, první měření vs. CV |
| 6–7 | Značky: vytisknout, nafotit, označit (Roboflow / Label Studio), trénink YOLOv8n |
| 8 | SignNet na Jetsonu (TRT, postprocessing), běh obou sítí naráz |
| 9 | Stavový automat, dashboard s výstupy sítí |
| 10–11 | Měření, ladění, video, grafy |
| 12–14 | README, prezentace, rezerva |

## Struktura repa
- `jetson/` – běží na autě (server, Xbox, CV, inference, web)
- `training/` – trénink na PC (line_model, detector)
- `tools/` – deploy, sync dat
- `docs/` – obrázky, výsledky pro prezentaci
