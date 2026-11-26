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

## Data a labelování
**Podlahy:** 3–4 různé podlahy na trénink (světlá dlažba/lino, dřevo/vzor, koberec, zelená),
**1 podlaha jen na test** (nikdy v tréninku) → metrika „funguje i na neviděné podlaze“.
~300–500 snímků na podlahu (celkem 1500–2000), zatáčky i rovinky, občas vyjet a vrátit se,
různé světlo. Na každé podlaze i snímky s překážkami. Podlahu pro živou ukázku zahrnout do tréninku.

**Labelování (většinou automatické, ručně jen kontrola):**
| Data | Jak vzniká popisek | Ruční práce |
|------|--------------------|-------------|
| Poloha čáry | předvyplní CV (kontrast), na stránce `/data` potvrdit / opravit kliknutím | ~1–2 h |
| Volno / blokováno | tlačítko na Xboxu držené při jízdě | jen smazat omyly |
| Značky | předtrénovaný open-vocabulary detektor (Grounding DINO / YOLO-World) navrhne rámečky, focení po třídách → třída podle složky; oprava v Label Studio | ~30–60 min |

## Trénink
Na Windows PC s RTX 3060 (ručně: klon repa, `pip install`, spustit skript) nebo na Macu M1 Pro (MPS).
Dataset z Jetsonu → zip → PC; výsledný `.onnx` zpět na Jetson → TensorRT. Skripty bez Linux-only závislostí.

## Rozhodovací logika (stavový automat)
`JÍZDA → (značka omezení) POMALU → (STOP) STOP 3 s → JÍZDA`,
`blokováno → STOP, dokud není volno` (✅ hotovo), `čára ztracena → hledání (už existuje)`,
`ostrá zatáčka → víceúhlové otočení` (viz níže).

### Ostré zatáčky (užší než poloměr otáčení auta)
Auto s natáčecími koly (Ackermann) má minimální poloměr otáčení – ostřejší zatáčku na jeden
zátah neprojede a musí couvnout. Řešení ve stavovém automatu, ne v síti (deterministické, vysvětlitelné):
1. **Poznat ji dopředu** – LineNet dává polohu čáry v 5 pásech; ze vzdáleného vs. blízkého pásu
   spočítáme zakřivení. Když je ostřejší, než auto zvládne (práh = změřený min. poloměr), zpomalit
   a zatočit naplno už na vjezdu.
2. **Když nestačí** (čára uteče do strany v blízkém pásu, nebo zmizí): *couvnout s koly natočenými
   na opačnou stranu* (příď se tím stočí k čáře) → *jet vpřed s plným rejdem* → opakovat, dokud čára
   není zase před autem (tříbodové otočení). Základ už je v `line_follower.py` (stavy `couva`/`hleda`),
   rozšíříme ho o opakování a ukončení podle polohy čáry místo pevných časů.
3. **Změřit min. poloměr otáčení** (plný rejd, kruh na zemi) → do prezentace a jako parametr.

## Metriky (slide „Shrnutí a metriky“)
- LineNet: MAE polohy čáry, přesnost detekce přítomnosti čáry, accuracy/F1 volno/blokováno – zvlášť na **neviděné podlaze**.
- SignNet: mAP@0.5, precision/recall po třídách.
- Jízda: CV vs. AI – počet kol bez vyjetí na různých podlahách, % zachycených překážek, FPS / latence na Jetsonu.

## Harmonogram
| Dny | Práce |
|-----|-------|
| 1 | ✅ Repo, struktura, deploy skript · ✅ aplikace s UI (Jízda/Data/Labelování/Trénink) · ✅ trénovací skript (Mac/PC) · ⏳ nasazení na Jetson |
| 2–3 | ✅ nahrávání (X, LB = překážka) · sběr na více podlahách |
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
