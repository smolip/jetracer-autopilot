# UAI/682 – výcuc na prezentaci a zkoušku

Výcuc z přednášek L1–L10 a cvičení E1–E3 (repo `uai_682_ap_ii`) propojený s naším projektem
**JetRacer Autopilot**. Témata, která v projektu opravdu používáme, jsou rozepsaná víc
a mají příklady přímo z našeho kódu. Hardwarová teorie, kterou projekt nepoužívá, je
jen stručně jako tahák.

**Hodnocení:** projekt 45 b (min. 20) · prezentace 35 b (min. 15) · ústní zkouška 20 b
(*otevřené dotazy k projektu a probrané látce*). Zkouška se tedy bude ptát hlavně
„proč jste to udělali takhle“ a teorii bude chtít vysvětlit na našem autě.

Značky v textu: 🔧 = jak to máme v projektu · 💬 = typická otázka u zkoušky · ⚠️ = past

---

## Obsah
0. [Otázky, které skoro jistě padnou](#0-otázky-které-skoro-jistě-padnou)
1. [Náš projekt za 2 minuty](#1-náš-projekt-za-2-minuty)
2. [Hardware pro AI: CPU, GPU, TPU, NPU, FPGA](#2-hardware-pro-ai-cpu-gpu-tpu-npu-fpga)
3. [Paměti, CUDA a ROCm](#3-paměti-cuda-a-rocm)
4. [Úložiště a NVLink (stručně)](#4-úložiště-a-nvlink-stručně)
5. [Neuronové sítě: od neuronu po CNN a Transformer](#5-neuronové-sítě-od-neuronu-po-cnn-a-transformer)
6. [Druhy učení](#6-druhy-učení)
7. [Příprava dat](#7-příprava-dat)
8. [Trénink: loss, optimizér, scheduler, přesnost čísel](#8-trénink-loss-optimizér-scheduler-přesnost-čísel)
9. [Overfitting a underfitting](#9-overfitting-a-underfitting)
10. [Metriky](#10-metriky)
11. [Frameworky a export modelu (ONNX, TensorRT)](#11-frameworky-a-export-modelu-onnx-tensorrt)
12. [Edge AI a optimalizace modelů](#12-edge-ai-a-optimalizace-modelů)
13. [Jetson Nano a řídicí logika auta](#13-jetson-nano-a-řídicí-logika-auta)
14. [Slovníček](#14-slovníček)

---

## 0. Otázky, které skoro jistě padnou

Krátké odpovědi. Podrobnosti jsou v kapitolách, na které odkazuje číslo v závorce.

| Otázka | Odpověď v jedné až dvou větách |
|---|---|
| Co auto dělá? | Jezdí samo po čáře z tmavého kabelu na různých podlahách a zastaví (nebo objede), když je na trase překážka. Ruční řízení Xbox ovladačem zůstává. (1) |
| Jakou síť používáte? | **LineNet** = ResNet18 předtrénovaná na ImageNetu, poslední vrstva nahrazená `Linear(512 → 11)`: 5× poloha čáry, 5× „je tam čára“, 1× „překážka“. (5.4) |
| Proč ResNet18? | Malá (11,2 M parametrů), dobře se převádí do TensorRT, na Nanu běží v reálném čase, má předtrénované váhy (transfer learning) a reziduální spoje řeší mizející gradient. (5.4) |
| Proč ne detektor objektů na překážky (YOLO)? | Detektor zná jen třídy, které viděl. Klasifikace *volno / blokováno* se učí „na trase je něco, co není podlaha ani čára“ a funguje i na nové předměty. Navíc sdílí páteř s čárou, takže je na Nanu skoro zadarmo. (1) |
| Je to regrese, nebo klasifikace? | Obojí najednou, tedy **multi-task**: poloha čáry je regrese, přítomnost čáry a překážka jsou binární klasifikace. (6) |
| Jakou máte loss? | `4·SmoothL1(poloha) + 0,5·BCE(čára je/není) + 0,5·BCE(překážka)`. SmoothL1 je Huberova ztráta. U překážky je `pos_weight` kvůli nevyváženosti. (8.1) |
| Jaký optimizér a scheduler? | AdamW (lr 1e-3, weight decay 1e-4) a OneCycleLR (warmup 15 % kroků, pak kosinový pokles). (8.2, 8.3) |
| Proč testovací podlaha? | Jednu podlahu nikdy nepoužijeme v tréninku. Měříme na ní, jestli síť **generalizuje** na neviděné prostředí. (7.6) |
| Proč validace po 10s blocích? | Sousední snímky jsou skoro stejné. Kdyby se míchaly náhodně, validace by „viděla“ trénovací data (**data leakage**) a vypadala by lépe, než je pravda. (7.6) |
| Jak se model dostane na auto? | PyTorch → **ONNX** (opset 11) → na Jetsonu `trtexec --fp16` → **TensorRT engine**. (11) |
| Proč FP16 a ne INT8? | GPU Maxwell v Nanu umí FP16 dvojnásobnou rychlostí oproti FP32, ale nemá rychlé INT8 instrukce. INT8 by navíc potřeboval kalibraci. FP16 přesnost prakticky nezhorší. (8.4, 12) |
| Proč běží inference na autě a ne v cloudu? | Latence a spolehlivost: auto musí reagovat za desítky ms a nesmí zastavit při výpadku Wi-Fi. (12) |
| Čím jste trénovali? | PyTorch na Macu M1 Pro (backend **MPS**) nebo na PC s RTX 3060 (**CUDA**). Skript si vybere sám. (3.3) |
| Jak víte, že AI je lepší než klasické CV? | Porovnáváme se **baseline** (detekce kontrastem): MAE polohy, přesnost detekce čáry a jízdu na různých podlahách, hlavně na té testovací. (10.4) |
| Co je overfitting a jak se mu bráníte? | Síť si pamatuje trénovací data a negeneralizuje. Bráníme se augmentací, předtrénovanou páteří, weight decay, výběrem nejlepší epochy podle validace a daty z více podlah. (9) |

---

## 1. Náš projekt za 2 minuty

```
 PC / Mac (prohlížeč + Xbox ovladač)        Jetson Nano (jetson/app.py, :8080)         Mac / PC s GPU (training/trainer.py)
 ┌───────────────────────────────┐  HTTP   ┌──────────────────────────────────┐ HTTP  ┌──────────────────────────────────┐
 │ Jízda · Data · Labelování ·   │ ──────► │ kamera → CV / LineNet (TensorRT) │ ◄───► │ stáhne snímky → trénuje ResNet18 │
 │ Trénink (průběh, grafy)       │ ◄────── │ řízení, sběr dat, modely         │       │ → metriky → ONNX → nahraje zpět  │
 └───────────────────────────────┘         └──────────────────────────────────┘       └──────────────────────────────────┘
```

**Celý řetězec jednoho snímku (to se hodí umět nakreslit):**

1. **Kamera** IMX219 (CSI): GStreamer `nvarguscamerasrc` 1280×720 @30 fps → `nvvidconv` zmenší na 640×360, aplikace zpracovává 20 fps (`jetson/camera.py`).
2. **Výřez** spodní části obrazu (35–99 % výšky, tedy kousek před autem) zmenšený na **256×96** px RGB (`shared/linenet_spec.py → crop()`).
3. **LineNet** v TensorRT (FP16) → 11 čísel: `x` čáry v 5 vodorovných **pásech** (−1 = vlevo, +1 = vpravo), 5× pravděpodobnost, že v pásu čára je, a 1× pravděpodobnost překážky.
4. **Chyba** = vážený průměr poloh čáry v pásech. Bližší pásy mají větší váhu (0,10 / 0,15 / 0,20 / 0,25 / 0,30) a vzdálené pomáhají předvídat zatáčku.
5. **PD regulátor** (`kp = 1,0`, `kd = 0,08`) → natočení kol. Plyn podle nastavené rychlosti.
6. **Stavový automat**: sleduje čáru / překážka → zastavit nebo objet / čára ztracena → hledat / zaseknuto → couvnout po vlastní stopě.
7. **Pojistky**: watchdog (bez povelu ze stránky 1 s → stop), bez snímku z kamery 0,3 s → stop.

**Dvě metody detekce čáry:**

| | Kontrast (CV, baseline) | LineNet (AI) |
|---|---|---|
| Princip | V kanálu jasu (HSV → V) morfologický **black-hat** (pixely tmavší než okolí v řádku) → práh → souvislé oblasti → vybere tu, která sahá až pod auto | ResNet18 se naučí polohu z označených snímků |
| Výhoda | Nepotřebuje data ani trénink, je vysvětlitelný | Funguje i tam, kde kontrast selže (vzorovaná podlaha, stíny, odlesky), a navíc hlásí překážky |
| Nevýhoda | Ladí se ručně (`contrast = 40`), plete si stíny a spáry s čárou | Potřebuje data, labely a trénink |
| Role | Předvyplňuje labely a slouží jako srovnání | Hlavní řízení |

🔧 **Webové rozhraní** má 4 stránky: **Jízda** (živý obraz, autopilot, nahrávání), **Data** (podlahy a co ještě nasbírat), **Labelování** (kontrola a oprava popisků kliknutím) a **Trénink** (spuštění na připojeném Macu/PC, grafy a správa modelů).

🔧 **Hardware:** Waveshare JetRacer, Jetson Nano 4 GB, JetPack 4.5.1 (Python 3.6, TensorRT 7.1), CSI kamera IMX219, Xbox ovladač připojený k PC (Gamepad API v prohlížeči). Aplikace běží jako systemd služba `jetracer-autopilot`.

---

## 2. Hardware pro AI: CPU, GPU, TPU, NPU, FPGA
*(L1, L3)*

### 2.1 Von Neumannova architektura a proč brzdí AI
- Data i instrukce jsou ve **stejné paměti** a CPU je načítá přes **jednu sběrnici**.
- Omezení pro AI:
  1. **Úzké hrdlo sběrnice**: CPU pořád čeká na data z paměti.
  2. **Sekvenční zpracování**: AI potřebuje obrovský paralelismus (násobení matic).
  3. **Datové sady**: trénink potřebuje paralelní přístup k velkému množství dat.
- Části: operační paměť, ALU, řadič, vstupní a výstupní zařízení.

### 2.2 CPU
- Málo silných jader (4–16) optimalizovaných na **nízkou latenci** jedné úlohy.
- **CISC** (x86): složité instrukce proměnné délky, kompaktní kód, ale hůř se pipelinuje.
- **RISC** (ARM, RISC-V): jednoduché instrukce stejné délky, snadný pipelining a nízká spotřeba.
  🔧 Jetson Nano má **4× ARM Cortex-A57** (AArch64, tedy RISC).
- **Pipelining**: fáze Fetch → Decode → Execute → Memory → Write back se překrývají. Zvyšuje **propustnost**, ne latenci jedné instrukce. Problémy (*hazards*): **datové** (instrukce čeká na výsledek předchozí), **řídicí** (větvení) a **strukturální** (dvě instrukce chtějí stejný HW).
- **Predikce větvení**: statická (always taken / not taken) nebo dynamická (1bitový prediktor, **2bitový saturační** prediktor, dvouúrovňový adaptivní). Při chybě se pipeline musí vyprázdnit (*flush*). Moderní prediktory mají přesnost přes 95 %.
- **Proč CPU nestačí na trénink:** málo paralelismu, optimalizace na latenci místo propustnosti a horší výkon na watt.

### 2.3 GPU 🔧 (důležité, Nano i RTX 3060 jsou NVIDIA GPU)
- Tisíce jednoduchých jader, která dělají **stejnou operaci na velkém množství dat**. Ideální na násobení matic a konvoluce.
- **SIMD** = jedna instrukce na více dat. **SIMT** (NVIDIA, 2006) = jedna instrukce pro skupinu **vláken**. Vlákna mohou mít vlastní větvení, ale při rozdílném větvení se obě větve vykonají postupně (neaktivní vlákna čekají), takže je to pomalé.
- **Warp** = 32 vláken, která se vykonávají najednou na 32 CUDA jádrech.
- **Kernel** = funkce spouštěná paralelně N vlákny (v CUDA `__global__`, volání `fun<<<bloky, vlákna>>>(...)`). Každé vlákno má své ID (index).
- **Streaming Multiprocessor (SM)** = hardwarový blok s CUDA jádry, registry, L1 cache a sdílenou pamětí. Blok vláken běží celý na jednom SM a SM ho rozdělí na warpy.
- Hierarchie: **vlákno → blok → grid**.
- Nevýhody: horší na sekvenční nebo nepravidelné úlohy, složitější programování a velká spotřeba (velké karty).

🔧 **Jetson Nano GPU:** architektura Maxwell, **128 CUDA jader** (1 SM), compute capability 5.3, ~472 GFLOPS v FP16. Žádná Tensor Cores. **RTX 3060** (Ampere): 3584 CUDA jader, Tensor Cores, 12 GB GDDR6. Proto trénujeme na PC/Macu a na Nanu jen spouštíme inferenci.

💬 *Proč jsou neuronové sítě rychlé na GPU?* Vrstva sítě je násobení matic (vstupy × váhy) a každý prvek výsledku jde spočítat nezávisle, takže tisíce jader počítají naráz. Konvoluce bez větvení se navíc dobře mapuje na warpy.

### 2.4 TPU (Google)
- **ASIC** jen na tenzorové operace. Jádro je **MXU** (Matrix Multiply Unit) postavená jako **systolické pole**: data protékají mřížkou násobiček a nemusí se pořád znovu načítat z paměti.
- TPU v1 (2015–16): 28 nm, 700 MHz, 40 W, **65 536 8bitových násobiček**, 24 MB SRAM (*Unified Buffer*), oproti tehdejším CPU/GPU 15–30× rychlejší a 30–80× lepší výkon na watt.
- Počítá v **INT8** (kvantizace) a později v **bfloat16**.
- Nevýhody: hlavně v Google Cloudu, nevhodné na nic jiného a drahý přechod.

### 2.5 NPU
- Akcelerátor **inference** integrovaný v SoC telefonů a notebooků (Apple Neural Engine v M1, A15…).
- Nevýhody: každý výrobce má jinou architekturu a chybí jednotné API.
- 🔧 Mac M1 Pro má Neural Engine, ale PyTorch trénuje přes **GPU (MPS)**, ne přes NPU.

### 2.6 FPGA
- Programovatelné logické bloky propojené programovatelnými spoji, které jde opakovaně přeprogramovat.
- Programuje se v **HDL** (VHDL, Verilog) nebo pomocí **HLS** (C/C++ → RTL, Vivado HLS) a pro AI třeba přes **Vitis AI** (Xilinx).
- **SoC FPGA** = ARM jádra + programovatelná logika na jednom čipu.
- Použití v AI: předzpracování signálu, inference s velmi nízkou latencí a malá spotřeba.

### 2.7 Srovnávací tabulka (naučit se)

| | CPU | GPU | TPU | NPU | FPGA |
|---|---|---|---|---|---|
| Zaměření | obecné, sekvenční | masivní paralelismus | tenzory (trénink i inference) | inference na zařízení | cokoliv po přeprogramování |
| Jádra / princip | málo silných | tisíce slabých, SIMT | systolické pole MXU | specializované MAC jednotky | vlastní obvod |
| Flexibilita | nejvyšší | vysoká | nízká | nízká | vysoká (HW) |
| Výkon na watt pro AI | nízký | střední | vysoký | vysoký | vysoký |
| Software | cokoliv | CUDA, ROCm, OpenCL | TensorFlow, JAX (XLA) | SDK výrobce | HDL, HLS, Vitis AI |
| 🔧 U nás | ARM v Jetsonu: kamera, CV, web | Maxwell v Jetsonu (inference), RTX 3060 / M1 (trénink) | – | – | – |

### 2.8 Trendy (L1)
Edge computing, IoT, AI na Edge a AI jako služba (AIaaS: AWS, Azure, GCP; platí se za volání). Víc v kapitole 12.

---

## 3. Paměti, CUDA a ROCm
*(L4)*

### 3.1 Typy pamětí

| | DDR | GDDR | HBM |
|---|---|---|---|
| Kde | RAM v PC | grafické karty | AI akcelerátory (A100, H100, MI300) |
| Princip | přenos na **obou hranách** taktu (proto „double data rate“), buňka = kondenzátor + tranzistor | optimalizace na **šířku pásma** pro GPU | **3D vrstvení** až 8 DRAM čipů propojených **TSV** (průchody křemíkem), čip leží vedle GPU na interposeru |
| Výhoda | levná, velká kapacita | velká propustnost | obrovská propustnost, nízká spotřeba |
| Nevýhoda | menší propustnost | dražší, víc hřeje | drahá a složitá výroba |

- **Hierarchie paměti GPU:** registry (32 bank, jedna na vlákno ve warpu) → L1 cache a **sdílená paměť** (na SM) → konstantní cache → L2 (společná pro všechny SM) → **globální paměť** (VRAM).
- GPU má oproti CPU **obrovské registry** (V100: 256 kB na SM, Xeon: 10,5 kB na jádro), ale vyšší latenci L1 (28 vs. 4 cykly). GPU skrývá latenci tím, že přepíná mezi warpy.

### 3.2 Proč je paměť pro AI kritická
- Při tréninku se do paměti musí vejít **váhy + aktivace všech vrstev (kvůli backpropagaci) + gradienty + stav optimizéru** (Adam má dva momenty navíc, tedy zhruba 3× víc než samotné váhy).
- Inference potřebuje jen váhy a aktuální aktivace, takže **řádově méně**.
- Příklad z přednášky: UNET s MobileNetV2 (224 px, batch 5) potřebuje ~6 GB při tréninku a ~400 MB při inferenci. Transformer typu SAM-L (1024 px) až ~35 GB na obrázek při tréninku.

🔧 **U nás:**
- **Jetson Nano: 4 GB LPDDR4 (25,6 GB/s) sdílené mezi CPU a GPU** (*unified memory*). Zároveň na nich běží systém, GStreamer, OpenCV, webový server, PyTorch a TensorRT. Proto potřebujeme malý model, FP16 a pevnou velikost vstupu.
- ResNet18: 11,2 M parametrů → ONNX v FP32 má **42,6 MB**, engine v FP16 zhruba polovinu.
- **Trénink na Nanu by nešel rozumně** (málo paměti i výkonu), proto běží na M1 Pro / RTX 3060 a na auto posíláme jen hotový model.
- Augmentaci děláme **přímo na GPU** (`augment()` v `linenet_train.py`), aby se data zbytečně nepřesouvala mezi CPU a GPU.

### 3.3 CUDA 🔧
- **Compute Unified Device Architecture** od NVIDIA (2006): platforma a programovací model pro obecné výpočty na GPU (C/C++, Python přes knihovny).
- Model: **kernel** se spouští v **gridu** **bloků** **vláken**. Vlákna v bloku sdílejí paměť a synchronizují se.
- Data musí být v paměti GPU. Přesun CPU ↔ GPU je pomalý, a proto se mu snažíme vyhnout.
- Nad CUDA stojí knihovny **cuDNN** (konvoluce a vrstvy sítí), **cuBLAS** (matice) a **TensorRT** (optimalizovaná inference).
- Výhody: vyspělý ekosystém a podpora FP8/FP16/BF16/FP32/FP64. Nevýhoda: **jen NVIDIA hardware** (vendor lock-in).

🔧 **Jak to používáme:**
- Trénink: `pick_device()` v `training/linenet_train.py` zvolí **CUDA** (RTX 3060), jinak **MPS** (Metal Performance Shaders, GPU v Apple Silicon), jinak CPU. Stejný kód tak běží všude.
- Jetson: TensorRT engine běží v CUDA. Vstupní a výstupní buffery na GPU alokujeme **přes PyTorch** (`torch.empty(..., device="cuda")`), protože na Jetsonu není pycuda (`jetson/trt_runner.py`).

### 3.4 ROCm (AMD)
- Open-source odpověď AMD na CUDA (2016, o 10 let později).
- Místo warpu (32 vláken) má **wavefront** (64 vláken), místo SM **Compute Unit**. Programuje se přes **HIP** (velmi podobné CUDA, existuje převodník), OpenMP nebo OpenCL.
- Výhody: otevřené řešení a levnější hardware. Nevýhody: hlavně profesionální karty (Instinct), hlavně Linux a menší komunita.

---

## 4. Úložiště a NVLink (stručně)
*(L5, pro náš projekt okrajové)*

| Pojem | Co si zapamatovat |
|---|---|
| **HDD** | Rotující plotny, čtecí hlava. Latence = vystavení hlavy + **rotační zpoždění** (7200 RPM ≈ 4,2 ms). Sekvenčně ~200 MB/s, náhodně jen ~0,3 MB/s |
| **CMR / SMR** | CMR: oddělené stopy, rychlý konzistentní zápis. SMR: stopy se překrývají jako střešní tašky, víc kapacity, ale pomalý přepis. Na RAID a NAS je SMR nevhodný |
| **SSD** | NAND flash, žádná mechanika. Řadič dělá **wear-leveling** (rovnoměrné opotřebení), mapování a ECC. **3D NAND** = buňky vrstvené na sebe |
| **SLC / MLC / TLC / QLC** | 1 / 2 / 3 / 4 bity na buňku. Víc bitů = víc kapacity a nižší cena, ale pomalejší a kratší životnost |
| **M.2** | Jen **tvar a konektor** (klíče B, M…). Uvnitř může být SATA nebo PCIe |
| **SATA + AHCI** | Max 6 Gb/s (~550 MB/s), **1 fronta × 32 příkazů**, navrženo pro HDD |
| **PCIe** | Point-to-point linky (x1, x4, x16). Každá generace zdvojnásobuje propustnost na linku |
| **NVMe** | Protokol navržený pro SSD na PCIe: až **64 tisíc front × 64 tisíc příkazů**, nízká latence |
| **AI a úložiště** | Nestrukturovaná data (obrázky), **metadata** k datasetům a modelům, **verzování** a auditovatelnost |
| **NVLink / NVSwitch** | Přímé rychlé propojení GPU ↔ GPU (řádově rychlejší než PCIe). NVSwitch propojí všechny GPU v serveru „každý s každým“. Potřebné pro trénink a inferenci obřích modelů rozdělených mezi více GPU |

🔧 **U nás:** Jetson bootuje i ukládá data z **microSD** (pomalé a náhodný zápis se opotřebovává). Proto při nahrávání ukládáme nejvýš 5 snímků za sekundu jako JPEG. Dataset má **metadata** (`index` se vzorky: podlaha, čas, polohy čáry, `blocked`, `checked`, `cv_xs`) a každý trénink má vlastní složku `training/runs/<id>/` s metrikami, grafy a ONNX. To je jednoduché **verzování modelů**.

---

## 5. Neuronové sítě: od neuronu po CNN a Transformer
*(L2, L6, L7)*

### 5.1 Neuron
$$y = \varphi\Big(\sum_i w_i x_i + b\Big)$$
- vstupy $x_i$, **váhy** $w_i$ (důležitost vstupu), **bias** $b$ (posun), **aktivační funkce** $\varphi$ (nelinearita)
- **Perceptron** (Rosenblatt, 1957): skoková aktivace, umí jen lineárně separovatelné úlohy (XOR neumí).
- **MLP** (vícevrstvý perceptron): vstupní, skryté a výstupní vrstvy. Je to **univerzální aproximátor**: s aspoň jednou skrytou vrstvou aproximuje libovolnou rozumnou funkci.
- **Backpropagation**: forward pass → spočítat chybu → backward pass (gradienty podle řetízkového pravidla od výstupu ke vstupu) → aktualizace vah: $w \leftarrow w - \alpha \frac{\partial E}{\partial w}$.

### 5.2 Aktivační funkce
Bez nelinearity by se libovolně hluboká síť „složila“ do jedné lineární vrstvy. Funkce musí být **diferencovatelná** kvůli backpropagaci.

| Funkce | Vzorec | Rozsah | Kde | Problém |
|---|---|---|---|---|
| Lineární | $x$ | ℝ | výstup **regrese** | žádná nelinearita |
| **Sigmoid** | $\frac{1}{1+e^{-x}}$ | (0, 1) | výstup **binární klasifikace** | saturace, tedy **mizející gradient** |
| Tanh | | (−1, 1) | RNN, LSTM brány | saturace |
| **ReLU** | $\max(0,x)$ | [0, ∞) | **skryté vrstvy** (standard) | „mrtvé neurony“ |
| Leaky ReLU / PReLU | $\max(0{,}01x, x)$ | ℝ | skryté vrstvy | řeší mrtvé neurony |
| **Softmax** | $\frac{e^{z_j}}{\sum e^{z_k}}$ | (0, 1), součet 1 | výstup **vícetřídové** klasifikace | – |
| GELU, Swish, ELU | | | Transformery, hluboké sítě | dražší výpočet |

🔧 **U nás:**
- Uvnitř ResNet18: **ReLU**.
- Výstup polohy čáry: **lineární** (regrese). Hodnota se až po síti ořízne na [−1, 1] (`spec.decode()`).
- Výstup „čára je“ a „překážka“: **sigmoid**, ale pozor:
  - při **tréninku** síť vrací **logity** (bez sigmoidy) a loss je `binary_cross_entropy_with_logits` (sigmoid + BCE v jednom kroku, numericky stabilnější),
  - v **nasazeném** modelu je sigmoid přidaný do wrapperu `Deployed`, takže Jetson dostane rovnou pravděpodobnosti.
- 💬 *Proč ne softmax?* Výstupy nejsou vzájemně výlučné třídy. Čára může být ve více pásech a překážka je nezávislá otázka. Jde o **multi-label**, tedy samostatná sigmoida na každý výstup.

### 5.3 CNN – konvoluční sítě 🔧
- **Konvoluční vrstva**: malé **filtry** (3×3, 5×5…) s naučitelnými váhami se posouvají po obraze a vytvářejí **feature maps**.
  - **Lokální konektivita**: neuron vidí jen malé okolí.
  - **Sdílení vah**: stejný filtr se použije všude, takže je málo parametrů a rys se najde kdekoliv v obraze.
- **Pooling** (max, avg, min): zmenšuje rozlišení, šetří výpočet, pomáhá proti overfittingu a dává odolnost vůči malému posunu.
- Typická CNN: [konvoluce → aktivace → pooling] × N → **flatten / global pooling** → plně propojené (dense) vrstvy → výstup.
- **Hierarchie rysů**: první vrstvy hledají hrany a barvy, střední textury a tvary, hluboké celé objekty.
- **BatchNorm** normalizuje aktivace v rámci batche, takže trénink je stabilnější a rychlejší. **Dropout** náhodně vypíná neurony a funguje jako regularizace.

🔧 **E3 vs. náš projekt:** Na cvičení E3 jsme v Kerasu stavěli vlastní CNN pes vs. kočka (4× Conv + MaxPool, Flatten, 3× Dense, BatchNorm, Dropout, výstup sigmoid, loss `binary_crossentropy`, optimizér `adam`, vstup 224×224). V projektu místo stavění od nuly bereme **předtrénovanou ResNet18**.

### 5.4 Modely na zpracování obrazu, které je „nutné si zapamatovat“ (L6)

| Model | Klíčová myšlenka |
|---|---|
| **VGG** (16/19) | Jednoduchá hluboká síť ze samých 3×3 konvolucí, hodně parametrů |
| **ResNet** 🔧 | **Reziduální bloky se skip connections**: $y = F(x) + x$. Gradient teče zkratkou, takže nemizí a jdou trénovat i velmi hluboké sítě (18–152 vrstev) |
| **EfficientNet** | Vyvážené škálování šířky, hloubky a rozlišení |
| **MobileNet** | **Depthwise separable** konvoluce, tedy málo parametrů. Pro mobily a edge zařízení |
| **SAM** | Segment Anything: univerzální segmentace |
| **ViT** | Transformer na obraz rozdělený na patche |

🔧 **Naše LineNet podrobně:**
```
vstup 1×3×96×256 (RGB 0–255)
  → normalizace (x − mean) / std        ← uvnitř modelu (wrapper Deployed)
  → ResNet18 (konvoluce + reziduální bloky, ReLU, BatchNorm)
  → global average pooling → 512 čísel
  → Linear(512 → 11)                    ← jediná nová vrstva
  → [x₁…x₅ | sigmoid(p₁…p₅) | sigmoid(blocked)]
```
- **11,2 M parametrů**, ~0,9 GMAC na snímek (ResNet18 na 224×224 má ~1,8 GMAC, náš vstup má asi polovinu pixelů).

💬 *Proč ResNet18 a ne MobileNet, když je MobileNet „pro edge“?*
1. Depthwise konvoluce mají málo výpočtu, ale na GPU (hlavně starším Maxwellu) se špatně využijí, protože je omezuje paměť a ne výpočet. ResNet18 v TensorRT na Nanu běží v pohodě v reálném čase.
2. ResNet18 je standard v ukázkách NVIDIA pro JetBot/JetRacer (road following, collision avoidance), takže víme, že se konverze ONNX → TensorRT 7.1 povede.
3. Je dost silná na generalizaci mezi podlahami a pořád dost malá.

💬 *Proč 5 pásů a ne jedno číslo „kam zatočit“?* Z rozdílu blízkého a vzdáleného pásu je vidět **zakřivení** trasy (zatáčka se dá poznat dopředu). Každý pás má vlastní „je tam čára?“, takže síť umí říct, že čára v dálce mizí. A stejné pásy používá i CV baseline, takže je jde 1:1 porovnat.

### 5.5 Sekvenční sítě (stručně)
- **RNN**: skrytý stav $h_t = \varphi(W_{xh}x_t + W_{hh}h_{t-1} + b)$. Problémy: mizející a explodující gradient, krátká paměť, nejde paralelizovat.
- **LSTM** (1997): **stav buňky** funguje jako „pásový dopravník“ a **tři brány** (sigmoid 0–1): **forget** (co zapomenout), **input** (co přidat) a **output** (co poslat ven). Pamatuje si delší závislosti.
- **GRU**: zjednodušené LSTM. **HONU**: neurony s nelinearitou mezi vstupy.
- **Transformer** („Attention is All You Need“, 2017):
  - **Self-attention**: $\text{Attention}(Q,K,V) = \text{softmax}\big(\frac{QK^\top}{\sqrt{d_k}}\big)V$. Každý prvek sekvence se „podívá“ na všechny ostatní.
  - **Multi-head attention**: víc hlav, každá zachytí jiné vztahy.
  - Bloky: attention + feed-forward + **reziduální spoje a normalizace**.
  - Výhoda: **paralelní zpracování** celé sekvence a dlouhé závislosti.
  - Encoder (BERT), decoder (GPT), encoder–decoder (T5, překlad).

### 5.6 LLM (stručně)
- Transformer natrénovaný na bilionech tokenů → **pre-training** → **fine-tuning** na úlohu → **prompt-tuning** (few-shot = s příklady, zero-shot = bez příkladů).
- Příklady: GPT-3 (175 mld. parametrů), BERT (340 M), T5 (11 mld.), Llama 3 (až 405 mld.), Gemini (multimodální).
- Omezení: **halucinace**, bezpečnost (únik dat, phishing), otázka souhlasu a autorských práv a cena škálování.
- 🔧 **E2: LLM při vývoji:** architekturu navrhuje člověk a AI dostává malé, přesně zadané kousky. Kód nechat zkritizovat jiným modelem nebo novou konverzací, vždy ho zkontrolovat ručně a brát AI jako juniorního vývojáře.

---

## 6. Druhy učení
*(L7)*

> Mitchell (1997): program se učí ze zkušenosti **E** vzhledem k úloze **T** a míře výkonu **P**, pokud se jeho výkon na T měřený P zlepšuje se zkušeností E.
> 🔧 T = určit polohu čáry a překážku ze snímku, E = označené snímky z jízd, P = MAE polohy a F1 překážky.

| Typ | Data | Úlohy / algoritmy | 🔧 U nás |
|---|---|---|---|
| **Supervised** (s učitelem) | označená (vstup + label) | **klasifikace** (log. regrese, SVM, stromy, kNN, NN), **regrese** | ✅ **hlavní**: poloha čáry = regrese, čára je/není a překážka = klasifikace |
| **Unsupervised** (bez učitele) | neoznačená | shlukování (K-Means, DBSCAN), asociace (Apriori), redukce dimenze (PCA), anomálie | – (CV baseline je ručně navržený algoritmus, ne učení) |
| **Semi-supervised** | trochu označených + hodně neoznačených | self-training (pseudo-labely), label propagation, co-training | ✅ **částečně**: labely předvyplní CV (jako pseudo-labely), člověk je jen zkontroluje a opraví |
| **Reinforcement** | odměny z prostředí | Q-learning, SARSA, DQN | – (auto by se muselo učit pokusem a omylem, na reálném autě nepraktické) |

🔧 **Transfer learning** (učení přenosem): váhy ResNet18 předtrénované na **ImageNetu** (1,2 M fotek, 1000 tříd) už umí hrany, textury a tvary. My vyměníme jen poslední vrstvu (`fc`) a **dotrénujeme celou síť** (fine-tuning všech vrstev, nic nezmrazujeme). Výhoda: stačí stovky až tisíce snímků místo milionů, trénink trvá sekundy až minuty a síť lépe generalizuje.

🔧 **Multi-task learning:** jedna páteř a tři úlohy (poloha, přítomnost, překážka). Sdílené rysy pomáhají všem úlohám a na Jetsonu stačí jeden průchod sítí.

---

## 7. Příprava dat
*(L3, E3)*

> „Neexistuje univerzální návod, každá data jsou unikátní problém.“ (L3)

### 7.1 Čištění
- Chybějící hodnoty: nahradit (průměr, medián, sousední hodnota) nebo vzorek vyřadit.
- Duplicity: odstranit, jinak uměle zvyšují váhu některých vzorků.
- Nekonzistentní formáty: sjednotit jednotky, typy a počet kanálů (E3: všechny obrázky musí mít 3 kanály).

🔧 **U nás:**
- Nenačitatelné snímky se přeskočí (`cv2.imread` vrátí `None`).
- **Stojící auto se nenahrává** (při plynu pod 0,05 by se ukládal pořád stejný snímek, tedy duplicity) a nahrává se **nejvýš 5 snímků/s** (`RECORD_PERIOD_S = 0,2`).
- Do tréninku jdou jen **zkontrolované** snímky (nebo volitelně i nezkontrolované). **Testovací podlaha jen zkontrolované**, aby metriky měřily proti správným labelům.
- Na stránce Labelování se mažou omylem nahrané snímky.

### 7.2 Normalizace a standardizace
- **Min-max:** $x' = \frac{x - \min}{\max - \min}$ → 0–1. Hodí se pro data s pevným rozsahem (pixely).
- **Z-skóre (standardizace):** $x' = \frac{x - \mu}{\sigma}$ → průměr 0, rozptyl 1. Hodí se pro neuronové sítě a data s přirozeným rozptylem.
- Bez sjednocení škály se síť učí špatně nebo vůbec.

🔧 **U nás:** **z-skóre po kanálech s ImageNet hodnotami** (`MEAN = [0,485; 0,456; 0,406]·255`, `STD = [0,229; 0,224; 0,225]·255`).
- 💬 *Proč ImageNet hodnoty, a ne naše vlastní?* Předtrénované váhy čekají vstup normalizovaný přesně takhle.
- 💬 *Proč je normalizace uvnitř modelu?* Jetson pošle surové pixely 0–255 a nemůže se stát, že by Jetson a trénink normalizovaly jinak. Specifikace vstupu je v jednom souboru `shared/linenet_spec.py`, který sdílí Jetson i trénink.

### 7.3 Nevyvážený dataset
- Problém: síť preferuje častější třídu. Accuracy pak lže (při 90 % negativních vzorků model „vždy ne“ má 90 %).
- Řešení: **oversampling** (kopie, SMOTE), **undersampling**, **vážená loss**, generativní doplnění (GAN).
- Metriky: **F1**, **ROC-AUC**, **balanced accuracy** = $\frac{1}{2}(\text{TPR} + \text{TNR})$.

🔧 **U nás:** snímků s překážkou je mnohem méně než volné trasy. Řešíme to **váženou loss**:
```python
pos_weight = min(10, počet_negativních / počet_pozitivních)
lb = F.binary_cross_entropy_with_logits(pb, tb, pos_weight=pos_weight)
```
Chyba na snímku s překážkou se tak počítá až 10× víc. Strop 10 brání tomu, aby pár pozitivních vzorků úplně přebilo zbytek. A u překážek sledujeme **F1, precision a recall**, ne jen accuracy (kapitola 10).

### 7.4 Anotace (labelování)
- Typy pro obraz: **klasifikace** (jeden štítek, často podle složky), **segmentace** (po pixelech), **bounding box**, **keypointy**.
- Text: klasifikace, entity, syntaktické značení. Zvuk: mluvčí, přepis, zvukové události.

🔧 **U nás (poloautomaticky):**

| Label | Jak vzniká | Typ anotace |
|---|---|---|
| Poloha čáry v 5 pásech | Předvyplní ji **CV kontrast** při nahrávání. Na stránce Labelování ji člověk potvrdí nebo opraví kliknutím, klávesa N = „žádná čára“. Celou stránku jde potvrdit naráz | **keypointy** (bod na pás) |
| Čára je / není v pásu | Odvozeno z toho, jestli má pás bod | klasifikace |
| Volno / blokováno | Při jízdě se drží tlačítko **LB** na Xboxu | klasifikace |

⚠️ **Zkreslení labelů (label bias):** když předvyplní CV a člověk opravu přehlédne, síť se naučí i chyby CV. Proto existuje příznak `checked` a testovací podlaha bere jen zkontrolované snímky.

### 7.5 Augmentace 🔧🔧
- **Geometrické**: rotace, převrácení, zvětšení, ořez. **Barevné**: jas, kontrast, saturace, odstín. **Šum**. **Deformace**: perspektiva, elastické.
- Cíl: víc rozmanitých dat zadarmo a robustnost vůči podmínkám, které v datech chybí (knihovna **albumentations**).

🔧 **Naše augmentace (`augment()` v `linenet_train.py`, běží na GPU, jen při tréninku):**

| Augmentace | Pravděp. | Proč |
|---|---|---|
| **Vodorovné zrcadlení** + **otočení znaménka** polohy čáry | 50 % | Zatáčky doleva = zrcadlené zatáčky doprava, dat je 2× víc. ⚠️ Label se musí převrátit taky (`tx = −tx`), jinak by síť dostávala nesmysly |
| Prohození barevných kanálů (RGB → BRG…) | 30 % | **Úplně jiná barva podlahy**. Síť se má učit tvar čáry, ne barvu podlahy |
| Převod na šedou | 15 % | Totéž: nezávislost na barvě |
| Jas a kontrast (×0,55–1,45, ±35) | vždy | Různé osvětlení, den a noc, lampa |
| Barevný nádech po kanálech (×0,85–1,15) | vždy | Teplé a studené světlo, vyvážení bílé kamery |
| **Stín** (tmavší svislý pruh přes část obrazu) | 35 % | Stíny nábytku a auta jsou hlavní slabina CV, které si je plete s čárou |
| Rozmazání (avg pool 3×3) | 20 % | Pohybová neostrost za jízdy |
| Gaussovský šum | vždy | Šum kamery při slabém světle |

💬 *Proč nepoužíváte rotaci nebo posun?* Kamera je pevně na autě a geometrie „čára → poloha v pásu“ by se posunem rozbila (label by přestal sedět). Zrcadlení jde, protože umíme přesně převrátit i label.

### 7.6 Rozdělení dat (train / val / test) 🔧🔧
- **Trénovací** sada: na ní se učí váhy.
- **Validační**: podle ní se vybírá nejlepší epocha a ladí hyperparametry. Síť se na ní neučí, ale *my* podle ní rozhodujeme.
- **Testovací**: použije se **jednou na konci**, je to poctivý odhad výkonu na nových datech.

🔧 **U nás (`split()`):**
1. **Testovací podlaha** (nebo více podlah) se nastavuje v UI jako role „test“. Celá jde **jen do testu** a v tréninku se nikdy neobjeví. To je metrika *„funguje i na neviděné podlaze“*.
2. Snímky z trénovacích podlah se rozdělí na **10sekundové bloky** (`CHUNK_S = 10`). **15 % bloků** jde do validace a zbytek do tréninku.
3. 💬 *Proč bloky a ne náhodné snímky?* Při 5 fps jsou snímky ze stejné vteřiny skoro identické. Při náhodném míchání by validace obsahovala „dvojčata“ trénovacích snímků (**data leakage**) a ukazovala by falešně dobrá čísla.

### 7.7 Extrakce a výběr rysů
- Extrakce: **PCA**, autoenkodéry, **konvoluční vrstvy** (CNN si rysy najde sama). Výběr: korelace, ANOVA, Forward selection, Backward elimination, RFE.
- 🔧 U nás rysy ručně nevybíráme. Dělá to CNN, což je hlavní výhoda deep learningu oproti CV baseline, kde jsme „rys“ (tmavší než okolí) navrhli ručně.
- 🔧 Jediný ruční „výběr rysů“ je **ořez obrazu** na pás před autem (ROI 35–99 % výšky): horizont, stěny a nábytek síť neuvidí vůbec.

---

## 8. Trénink: loss, optimizér, scheduler, přesnost čísel
*(L8)*

Pojmy: **epocha** = jeden průchod celou trénovací sadou · **batch** = vzorky pro jeden krok (u nás 64) · **learning rate** α = velikost kroku · **gradient** = směr největšího růstu loss (jdeme proti němu).

### 8.1 Loss funkce 🔧🔧
- **Loss** = chyba na jednom vzorku, **cost** = průměr přes dataset nebo batch.
- Regrese:
  - **MSE** $\frac{1}{n}\sum(y-\hat y)^2$: hladká, ale citlivá na outliery.
  - **MAE** $\frac{1}{n}\sum|y-\hat y|$: odolná vůči outlierům, ale v nule nemá derivaci.
  - **Huber**: pro malé chyby se chová jako MSE, pro velké jako MAE. Parametr δ určuje přepnutí.
- Klasifikace:
  - **binární**: sigmoid + **BCE** $-[y\log\hat y + (1-y)\log(1-\hat y)]$,
  - **vícetřídová**: softmax + **categorical cross-entropy** (*sparse* varianta bere číslo třídy místo one-hot),
  - **multi-label**: sigmoid na každý výstup + BCE na každý zvlášť.
- Vlastní (custom) loss se píše jako funkce `(y_true, y_pred)`. Generativní modely mají vlastní ztráty (VAE: rekonstrukce + KL, GAN: adverzární).

🔧 **Naše loss je vlastní, složená ze tří částí (`loss_fn`):**
```python
lx = SmoothL1(pred_x, label_x, beta=0.1), počítá se JEN v pásech, kde čára opravdu je
lp = BCE_with_logits(pred_present, label_present)
lb = BCE_with_logits(pred_blocked, label_blocked, pos_weight)
loss = 4·lx + 0.5·lp + 0.5·lb
```
- **SmoothL1 = Huberova ztráta**. Malé odchylky polohy (do 0,1) trestá kvadraticky a velké lineárně, takže jeden špatný label nebo zvláštní snímek nerozhodí trénink jako u MSE.
- **Maska**: kde čára není, poloha nemá smysl a do loss se nepočítá. Učí se tam jen „čára tu není“.
- **Váhy 4 / 0,5 / 0,5**: poloha čáry je pro řízení nejdůležitější a má i menší číselný rozsah, proto ji posilujeme.
- Jde o **multi-label** úlohu (kapitola 5.2), proto samostatné BCE, ne softmax.

### 8.2 Optimizéry

| Metoda | Myšlenka | Výhoda | Nevýhoda |
|---|---|---|---|
| **GD** | $\theta \leftarrow \theta - \alpha\nabla J$ přes celý dataset | jednoduchý | pomalý, paměťově náročný |
| **SGD** | gradient z 1 vzorku | rychlé kroky, málo paměti | velký šum |
| **Mini-batch GD** | gradient z batche (32, 64, 128…) | **standard v praxi** | lokální minima, volba batch size |
| GD + Armijo | line search hledá krok, který zaručí pokles | garantovaný pokles | drahé |
| **Momentum** | $v \leftarrow \beta v + (1-\beta)\nabla J$, krok podle $v$ | méně osciluje, „valí se“ do minima | hyperparametr β (~0,9) |
| **NAG** | gradient se počítá v bodě, kam nás momentum zanese | menší přestřelení | – |
| **AdaGrad** | lr pro každou váhu ÷ odmocnina součtu kvadrátů gradientů | dobrý na řídká data | lr klesá k nule |
| **RMSProp** | místo součtu exponenciální průměr | lr neumře | ladění γ |
| **AdaDelta** | nepotřebuje explicitní α | – | výpočetně dražší |
| **Adam** | **momentum (1. moment) + RMSProp (2. moment) + korekce biasu** | rychlý, robustní, **výchozí volba** | víc paměti (2 stavy na váhu) |

Vzorec Adama (umět aspoň slovně):
$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$ · $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$ · $\hat m_t = \frac{m_t}{1-\beta_1^t}$, $\hat v_t = \frac{v_t}{1-\beta_2^t}$ · $\theta \leftarrow \theta - \frac{\alpha\,\hat m_t}{\sqrt{\hat v_t}+\epsilon}$ (typicky β₁ = 0,9, β₂ = 0,999, ε = 1e-8)

🔧 **U nás: AdamW** (`lr = 1e-3`, `weight_decay = 1e-4`).
- 💬 *Co je W?* **Decoupled weight decay**: váhy se v každém kroku trochu zmenší, nezávisle na adaptivním lr. Je to L2 regularizace, která proti overfittingu funguje u Adama správně. Klasická L2 přičtená do gradientu se u Adama „rozmělní“ adaptivním dělením.

### 8.3 Learning rate scheduler
- Na začátku se hodí velké kroky (rychle se dostat k dobré oblasti), na konci malé (jemně doladit a nepřestřelit).
- **StepLR**: každých N epoch lr × γ (např. každých 30 epoch × 0,1).
- **ReduceLROnPlateau**: sníží lr, když se validační loss X epoch nezlepšuje.
- **CosineAnnealingLR**: lr klesá po kosinusovce k ~0 (varianta *warm restarts* ho cyklicky zvedá).
- **Warmup**: prvních pár kroků lr pomalu roste od malé hodnoty. Na začátku jsou gradienty nové hlavy velké a náhodné, vysoký lr by „rozbil“ předtrénované váhy.

🔧 **U nás: OneCycleLR** = warmup + kosinový pokles v jednom:
```python
OneCycleLR(opt, max_lr=1e-3, total_steps=epochy × batchů_na_epochu, pct_start=0.15)
```
- prvních **15 %** kroků lr roste k 1e-3 (warmup), zbytek kosinově klesá skoro k nule,
- scheduler se volá **po každém batchi**, ne po epoše.
- 🔧 Na grafu loss z tréninku je to typicky vidět: validační loss v prvních epochách (vrchol lr) může skákat a pak, jak lr klesá, se ustálí (kapitola 9.2).

### 8.4 Přesnost čísel a mixed precision 🔧

| Formát | Bity (znaménko / exponent / mantisa) | Rozsah | Přesnost | Použití |
|---|---|---|---|---|
| **FP32** | 1 / 8 / 23 | velký | vysoká | výchozí trénink |
| **FP16** | 1 / 5 / 10 | **malý** (max ~65 504, malé gradienty podtečou na 0) | střední | inference, mixed precision na GPU |
| **BF16** (Google Brain) | 1 / **8** / 7 | **stejný jako FP32** | nižší | trénink na TPU a moderních GPU |
| **INT8** | celé číslo | po kvantizaci | nízká | inference (TPU v1, edge) |

- **Mixed precision**: násobení matic běží v FP16/BF16 (rychlé, polovina paměti) a **master váhy a akumulace zůstávají v FP32**.
- U FP16 je potřeba **loss scaling**: loss se vynásobí velkým číslem, aby gradienty nepodtekly, a před aktualizací vah se zase vydělí.
- **BF16** má stejný exponent jako FP32, takže loss scaling nepotřebuje. Proto ho Google zvolil pro TPU: menší násobičky (~8× menší než FP32) a pořád stabilní trénink.

🔧 **U nás:**
- **Trénink v FP32** (mixed precision nepoužíváme). Model je malý a trénink trvá sekundy, takže zrychlení by nestálo za riziko numerických problémů a za rozdílné chování MPS a CUDA.
- **Inference v FP16** (`trtexec --fp16`). Maxwell v Nanu umí FP16 **dvojnásobnou rychlostí** oproti FP32 a engine je poloviční. Při inferenci nejsou gradienty, takže malý rozsah FP16 nevadí a přesnost polohy čáry se nezmění.

---

## 9. Overfitting a underfitting
*(L7)*

### 9.1 Teorie
- **Bias** = systematická chyba z příliš jednoduchého modelu. **Variance** = citlivost na konkrétní trénovací data (model se naučí šum).

| | Underfitting | Overfitting |
|---|---|---|
| Train chyba | **vysoká** | **nízká** |
| Val/test chyba | vysoká | **vysoká** (velká mezera mezi train a val) |
| Bias / variance | vysoký bias | vysoká variance |
| Příčiny | model moc jednoduchý, málo epoch, málo dat a rysů, přehnaná regularizace, špatná normalizace | model moc složitý, málo dat, chybí regularizace |
| Řešení | větší model, víc epoch, lepší rysy, méně regularizace | **víc dat**, **augmentace**, menší model, **early stopping**, **dropout**, **L1/L2 (weight decay)** |

- **Dobrý fit**: train i val chyba nízké a blízko sebe. Trénink se ideálně ukončí těsně předtím, než validační chyba začne růst.

🔧 **Čím se bráníme overfittingu:**
1. Data z **více podlah** a silná **augmentace** (kapitola 7.5)
2. **Předtrénovaná páteř** (rysy z ImageNetu jsou obecné)
3. **Weight decay** v AdamW
4. **Výběr nejlepší epochy podle validační loss** (`best_state`). Na konci se načtou váhy z nejlepší epochy, ne z poslední. Funguje to jako early stopping bez předčasného ukončení.
5. **Validace po časových blocích** (bez úniku dat) a **testovací podlaha**, takže overfitting na prostředí vůbec uvidíme

### 9.2 Naše tréninky – rozbor (doplnit skutečná čísla)

> 📝 **Doplňte z vašich dvou tréninků na reálných podlahách.** Najdete je na stránce **Trénink** (graf loss, srovnání AI vs. kontrast a metriky po podlahách) nebo na počítači, kde trénink běžel, ve složce `training/runs/<id>/` (`metrics.json`, `loss.png`, `ai_vs_cv.png`).

| | Trénink 1 | Trénink 2 |
|---|---|---|
| Počítač / zařízení (CUDA / MPS) | | |
| Epoch, čas tréninku | | |
| Snímků train / val / test | | |
| Val MAE polohy | | |
| **Test MAE polohy (neviděná podlaha)** | | |
| Test MAE kontrastu (CV) na stejných snímcích | | |
| Test přesnost „čára je/není“ | | |
| Překážka: accuracy / precision / recall / F1 | | |

**Jak čísla číst (na tohle se bude zkoušející ptát):**
- **Train loss klesá, val loss taky a drží se blízko** → dobrý fit. **Train klesá, val roste** → overfitting. **Obě vysoké** → underfitting (málo epoch nebo dat).
- **Test MAE ≈ val MAE** → síť generalizuje i na podlahu, kterou nikdy neviděla. **Test MAE výrazně horší** → síť se naučila konkrétní podlahy (chce to víc podlah a silnější augmentaci).
- **Skoky val loss na začátku** jsou normální: OneCycleLR má v prvních 15 % kroků nejvyšší lr (kapitola 8.3), pak se křivka uklidní.
- **AI vs. CV:** kde má AI menší MAE nebo lepší přesnost přítomnosti než kontrast, hlavně na testovací podlaze, je to hlavní argument projektu.
- **Překážka: dívejte se na recall a F1, ne na accuracy.** Překážek je v datech málo, takže model, který nikdy nehlásí překážku, má pořád vysokou accuracy a přitom je k ničemu. Když je ve validaci málo nebo žádné snímky s překážkou, je `val_blocked_acc` zavádějící.
- ⚠️ **Zkreslení labelů:** labely předvyplňuje CV. Na snímcích, kde je nikdo neopravil, se CV porovnává samo se sebou a jeho chyba vyjde uměle malá. Proto se na testovací podlaze berou jen zkontrolované snímky.

---

## 10. Metriky
*(L9)*

### 10.1 Regresní metriky

| Metrika | Vzorec | Vlastnosti |
|---|---|---|
| **MAE** | $\frac1N\sum\lvert y-\hat y\rvert$ | v jednotkách dat, snadná interpretace, odolná vůči outlierům |
| **MSE** | $\frac1N\sum(y-\hat y)^2$ | trestá velké chyby, hladká (vhodná jako loss), jednotky na druhou |
| **RMSE** | $\sqrt{\text{MSE}}$ | zpět v jednotkách dat, pořád citlivá na velké chyby |
| **RMSLE** | RMSE logaritmů $(y+1)$ | relativní chyba, pro hodnoty přes několik řádů, víc trestá podhodnocení, nejde pro záporné hodnoty |
| **R²** | $1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}$ | podíl vysvětlené variability, 1 = perfektní, 0 = jako průměr, může být < 0 |
| **Adjusted R²** | $1-(1-R^2)\frac{n-1}{n-k-1}$ | trestá zbytečné vstupní proměnné |

🔧 **U nás: MAE polohy čáry.** Poloha je na škále −1 (levý okraj) až +1 (pravý okraj), takže **MAE 0,04 ≈ 2 % šířky obrazu**. MAE je vidět přímo v pixelech a je srozumitelnější než MSE. Počítá se jen v pásech, kde čára podle labelu **je** a kde ji model taky našel. Jestli čáru našel, měří zvlášť „přesnost přítomnosti“.

### 10.2 Klasifikační metriky

**Confusion matrix (matice záměn):**

| | předpověď: volno (N) | předpověď: blokováno (P) |
|---|---|---|
| **skutečně volno** | TN ✅ | **FP** = zbytečné zastavení |
| **skutečně blokováno** | **FN** = **náraz do překážky** ❌ | TP ✅ |

| Metrika | Vzorec | Otázka |
|---|---|---|
| **Accuracy** | $\frac{TP+TN}{\text{vše}}$ | kolik celkem správně? Lže u nevyvážených dat |
| **Precision** | $\frac{TP}{TP+FP}$ | když hlásí překážku, je tam opravdu? (málo planých poplachů) |
| **Recall** (TPR, senzitivita) | $\frac{TP}{TP+FN}$ | kolik skutečných překážek zachytil? (málo přehlédnutých) |
| **F1** | $2\frac{P\cdot R}{P+R} = \frac{2TP}{2TP+FP+FN}$ | harmonický průměr. Spadne, když je jedna z nich nízká |
| **Log loss** | = BCE | jak dobře sedí **pravděpodobnosti** (kalibrace) |
| **ROC / AUC** | TPR vs. FPR přes všechny prahy | 0,5 = náhoda, 1 = ideál. U silné nevyváženosti radši **PR křivka** |
| **Balanced accuracy** | $\frac12(\text{TPR}+\text{TNR})$ | accuracy, kde mají obě třídy stejnou váhu |

- Precision a recall jdou proti sobě: snížení prahu zvýší recall a sníží precision.

### 10.3 Jak vybrat metriku 🔧
> Přednáška L9 na to odpovídá „Těžká otázka :)“. Odpověď: **podle ceny chyb v dané aplikaci.**

🔧 **U nás:**
- **Překážka: důležitější je recall než precision.** FN = auto narazí, FP = auto zbytečně chvíli stojí. Proto `pos_weight` v loss (síť víc trestáme za přehlédnutí) a F1 jako souhrn.
- V řízení navíc práh zastavení se **hysterezí**: zastaví při p > **0,7** potvrzené **3 snímky po sobě** a rozjede se až při p < **0,4**. Tím se omezí FP z jednoho šumového snímku a auto „necuká“ na hranici.
- **Poloha čáry: MAE** (srozumitelná, v jednotkách obrazu) + **přesnost detekce přítomnosti** (ztráta čáry je pro řízení horší než malá odchylka).
- **Vždy zvlášť na testovací (neviděné) podlaze**, to je hlavní otázka projektu.

### 10.4 Projektové metriky (slide „Shrnutí a metriky“)
- LineNet: MAE polohy, přesnost přítomnosti čáry a F1 / precision / recall překážky, **po podlahách**, zvlášť validace a test.
- **AI vs. CV** na stejných snímcích (graf `ai_vs_cv.png` z tréninku).
- Jízda: počet kol bez vyjetí na různých podlahách, % zachycených překážek.
- Výkon na Jetsonu: **latence inference** LineNet v TensorRT FP16 vyšla při dřívějším měření **~9 ms** na snímek v 5W režimu (stránka ukazuje aktuální `ms`, `trtexec` hlásí „GPU Compute mean“). Převod ONNX → engine trvá na Nanu ~3,4 min. Doplňte ještě **FPS** celé smyčky (kamera 20 fps).

---

## 11. Frameworky a export modelu (ONNX, TensorRT)
*(L3, L6)*

### 11.1 TensorFlow, Keras, PyTorch

| | TensorFlow | Keras | PyTorch |
|---|---|---|---|
| Autor | Google | původně samostatný, teď součást TF | Meta |
| Styl | dříve **statický výpočetní graf** + session (TF1), od TF2 eager | vysoká abstrakce, `model.compile()` + `fit()` | **dynamický graf, eager**, „pythonovský“ |
| Silné stránky | produkce, TF Lite, TF Serving, TF.js, TPU | rychlý start, výuka | výzkum, ladění, flexibilita |
| Ukládání modelu | **SavedModel** (graf + váhy) | **HDF5** (.h5) | `state_dict` = **jen váhy**, architektura je v kódu |

- TF1 pojmy: výpočetní graf, session, `Variable` (proměnná) vs. konstanta, `placeholder` (v TF2 zrušený, data se předávají přímo).
- Další nástroje: **OpenVINO** (Intel: Model Optimizer + Inference Engine), **ONNX Runtime**, **TensorRT** (NVIDIA), OpenCL (otevřený standard pro paralelní výpočty).

🔧 **U nás PyTorch**, protože:
- standardně obsahuje předtrénované modely (`torchvision.models.resnet18`) a běží na **CUDA i MPS** stejným kódem,
- vlastní loss, augmentace na GPU a vlastní trénovací smyčka se v něm píšou přirozeně,
- export do ONNX je vestavěný (`torch.onnx.export`).

### 11.2 ONNX jako prostředník 🔧
- **Open Neural Network Exchange**: otevřený formát grafu sítě (operace + váhy) nezávislý na frameworku.
- Export z PyTorch (`torch.onnx.export`) nebo TF (`tf2onnx`), import do jiného frameworku, nebo přímo **ONNX Runtime**, **TensorRT** či **OpenVINO**.
- Omezení: ne všechny operace jsou podporované a **verze (opset) musí sedět** s cílovým runtime.

🔧 **Náš export (`export_onnx()`):**
- exportuje se wrapper `Deployed`, takže **normalizace i sigmoidy jsou součástí grafu**,
- **opset 11, IR verze 6**: nejnovější, co umí **TensorRT 7.1** na JetPacku 4.5 (novější opset by Jetson nenačetl),
- **pevný tvar vstupu 1×3×96×256** (žádné dynamické osy). TensorRT pak optimalizuje přesně pro tento tvar,
- `do_constant_folding=True`: konstantní části grafu se předpočítají.

💬 *Proč nejde poslat rovnou `.pt` soubor?* PyTorch `state_dict` obsahuje jen váhy a k načtení je potřeba Python kód modelu a PyTorch stejné verze. Jetson má Python 3.6 a starý PyTorch, Mac nový. ONNX je nezávislý popis grafu a TensorRT ho umí převzít.

### 11.3 TensorRT 🔧
- Optimalizátor a runtime NVIDIA pro **inferenci**:
  - **fúze vrstev** (konvoluce + BatchNorm + ReLU = jeden kernel, méně přístupů do paměti),
  - **snížení přesnosti** (FP16, INT8 s kalibrací),
  - **výběr nejrychlejších kernelů** pro konkrétní GPU (autotuning) a optimalizace paměti.
- Výsledek je **engine** (`.engine`), který je **vázaný na konkrétní GPU a verzi TensorRT**. Proto se staví až na Jetsonu.

🔧 **U nás (`jetson/models.py`):** Trénovací počítač nahraje ONNX přes HTTP na Jetson a ten spustí:
```
trtexec --onnx=model.onnx --saveEngine=model.engine --explicitBatch --fp16 --workspace=256
```
- `--workspace=256` = max 256 MB pracovní paměti pro optimalizaci (Nano má jen 4 GB sdílené paměti).
- `trtexec` zároveň udělá benchmark a z něj ukládáme **latenci** modelu.
- `jetson/trt_runner.py` engine načte, alokuje buffery na GPU přes PyTorch a volá `execute_v2`. Model se načítá **na pozadí** (import torch a TensorRT trvá ~15 s) a po načtení se jednou „zahřeje“ prázdným snímkem.
- V UI jde mezi modely přepínat. Aktivní model se přenačte za běhu.

**Celá pipeline:**
```
Jetson: nahrávání snímků + CV labely → web: kontrola labelů
   → Mac/PC: stáhne dataset → PyTorch trénink (CUDA/MPS, FP32) → metriky + grafy
   → ONNX (opset 11) → HTTP upload → Jetson: trtexec --fp16 → TensorRT engine
   → aktivace v UI → autopilot jezdí s AI
```

---

## 12. Edge AI a optimalizace modelů
*(L2, L3, L10)*

### 12.1 Edge computing
- Výpočet **co nejblíž zdroji dat** (zařízení, lokální server) místo vzdáleného cloudu.
- Vrstvy: **device edge** (senzor, kamera, vozidlo) → lokální uzly a brány → regionální edge datacentra → centrální cloud. **Fog computing** = mezivrstva mezi edge a cloudem.
- Výhody: **nízká latence**, **funguje bez připojení**, **soukromí** (data neopouští zařízení, GDPR), **menší přenos dat** a škálovatelnost.
- Výzvy: **omezený výkon a paměť**, **napájení a teplo**, bezpečnost mnoha rozptýlených zařízení (fyzický přístup, aktualizace) a správa dat.

| | Cloud | Edge |
|---|---|---|
| Výkon | prakticky neomezený | omezený |
| Latence | desítky až stovky ms + síť | jednotky až desítky ms |
| Bez internetu | nefunguje | funguje |
| Soukromí | data odcházejí | data zůstávají |

🔧 **Proč auto musí počítat lokálně (edge):** při 20 fps má celá smyčka na snímek 50 ms. Cesta do cloudu přes Wi-Fi nebo hotspot má odezvu kolísající až kolem 0,4 s (proto má watchdog toleranci 1 s) a při výpadku sítě by auto „oslepo“ jelo dál. U nás je **inference na Jetsonu** a „cloud“ (Mac/PC) slouží **jen k tréninku**, který na čase nezávisí. Stejné rozdělení má **životní cyklus Edge AI aplikace** od NVIDIA: sběr dat → trénink v datacentru → optimalizace → nasazení na edge → sběr nových dat.

### 12.2 Techniky optimalizace modelů

| Technika | Princip | 🔧 Používáme? |
|---|---|---|
| **Kvantizace** | menší přesnost čísel: FP32 → FP16 → INT8. Model je 2–4× menší a rychlejší, přesnost klesne málo (Inception: 91 MB → 23 MB) | ✅ **FP16** v TensorRT. INT8 ne: Maxwell (CC 5.3) nemá rychlé INT8 instrukce a potřeboval by kalibrační dataset |
| **Pruning** (prořezávání) | odstranit nevýznamné váhy nebo celé filtry | ❌ ResNet18 je dost rychlá, pruning by přidal složitost a riziko |
| **Distilace** | velký model (učitel) učí malý model (studenta) napodobovat své výstupy | ❌ (jedna malá síť) |
| **Fúze vrstev, autotuning** | TensorRT spojí konvoluci, BN a ReLU a vybere nejrychlejší kernely | ✅ automaticky v TensorRT |
| **Menší vstup / ROI** | počítat jen to, co je potřeba | ✅ výřez **256×96** místo celého 640×360 snímku |
| **Volba architektury** | MobileNet, EfficientNet… | ✅ ResNet18 (nejmenší ResNet) |
| **Sdílení páteře** | víc úloh v jednom průchodu | ✅ čára + překážka v jedné síti |

- **Micro/Nano LLM**: zmenšené jazykové modely pro edge (DistilGPT2 82 M parametrů, DistilBERT…).

---

## 13. Jetson Nano a řídicí logika auta
*(E1, E2 + náš kód)*

### 13.1 Jetson Nano Developer Kit
- SoC: **4× ARM Cortex-A57** + **GPU Maxwell, 128 CUDA jader**, **4 GB LPDDR4** sdílené mezi CPU a GPU. Úložiště je microSD (min. 64 GB).
- Konektory: **MIPI CSI-2** kamera, 4× USB 3.0, gigabitový Ethernet, HDMI + DisplayPort, **40pinový GPIO** konektor, napájení přes micro-USB nebo DC jack (5 V).
- **Režimy napájení**: **MAXN 10 W** (všechna 4 jádra, plný takt) / **5 W** (2 jádra, nižší takty). Přepíná se `sudo nvpmodel -m 0` (10 W) nebo `-m 1` (5 W). Podle návodu E1 se JetRacer přepíná do **5W režimu**, aby Jetson neodebíral víc proudu, než baterie zvládne dodat. Je to typický kompromis Edge AI mezi výkonem a spotřebou. 🔧 Náš Jetson jede v **5W režimu** a LineNet i tak stihne inferenci za ~9 ms.
- **JetPack** = Ubuntu (L4T) + CUDA + cuDNN + **TensorRT** + GStreamer. U nás JetPack 4.5.1, TensorRT 7.1, Python 3.6.
- **JetRacer** (Waveshare): podvozek s **Ackermannovým řízením** (natáčecí přední kola, servo) a DC motorem přes PWM řadič na I²C (`nvidia_racecar.py`: `car.steering` a `car.throttle` v rozsahu −1…1).

🔧 **Co jsme na hardwaru řešili:**
- Motor je zapojený obráceně, proto `THROTTLE_SIGN = −1`.
- **Minimální plyn ~0,22**: pod ním auto (hlavně s koly na plný rejd) nepojede.
- Kamera přes GStreamer v paměti NVMM. Při násilném ukončení se zasekne démon `nvargus-daemon`, proto ho systemd služba před startem restartuje.
- Wi-Fi a hotspot mají kolísavou odezvu, proto watchdog 1 s (ruční řízení) a 2 s (autopilot).

### 13.2 Řízení: PD regulátor 🔧
$$\text{řízení} = K_p \cdot e + K_d \cdot \frac{de}{dt}$$
- $e$ = vážená odchylka čáry od středu (−1…1) z 5 pásů.
- **P** (`kp = 1,0`): čím dál je čára od středu, tím víc zatočit.
- **D** (`kd = 0,08`): reaguje na **rychlost změny** chyby a tlumí kmitání („had“). Derivace je vyhlazená (`DERIV_SMOOTH = 0,3`).
- **I** nepoužíváme: trvalá odchylka tu nevzniká a integrační složka by při ztrátě čáry „nabíhala“.
- Poloha z AI se navíc vyhlazuje mezi snímky (exponenciální průměr, `ai_smooth = 0,5`).
- Parametry jdou měnit za jízdy z webu.

### 13.3 Stavový automat 🔧
| Stav | Kdy | Co dělá |
|---|---|---|
| **sleduje** | čára nalezena | PD řízení podle čáry |
| **ztráta čáry** | čára zmizí | ještě 0,25 s jede podle posledního řízení, pak **hledá**: couvne s koly **od** čáry (příď se stočí k ní) a pak jede s plným rejdem **k** čáře. Je to tříbodové otočení, max 8 pokusů, po 4 neúspěšných zkusí druhou stranu |
| **překážka → stop** | p(blokováno) > 0,7 tři snímky po sobě | stojí, dokud p < 0,4 (hystereze) |
| **objíždí** | překážka a zapnuté objíždění | fáze: čeká 0,6 s (zmizí ruka?) → couvne → vybočí → jede podél → vrací se k čáře → hledá čáru. **Stranu vybere podle volné podlahy** vlevo a vpravo (barevná vzdálenost v Lab od barvy podlahy). Když se při objíždění zasekne, couvne a zkusí druhou stranu |
| **zaseknuto** | dává plyn, ale obraz se 1,5 s nemění (rozdíl snímků < 1,2) | couvne **po vlastní stopě** (přehraje posledních až 4 s povelů obráceně) a pak hledá čáru |

💬 *Proč je manévr v kódu a ne v síti?* Je **deterministický, vysvětlitelný a laditelný**. Síť dodává vnímání (kde je čára, je tam překážka) a rozhodování je klasický řídicí kód. Auto nemá enkodéry ani dálkoměr, takže manévry se řídí časem a obrazem.

💬 *Proč couvá při ostré zatáčce?* Auto s Ackermannovým řízením má **minimální poloměr otáčení**. Zatáčku ostřejší než tento poloměr na jeden zátah neprojede, a proto tříbodové otáčení.

---

## 14. Slovníček

| Pojem | Vysvětlení |
|---|---|
| **AdamW** | Adam s odděleným weight decay (náš optimizér) |
| **Augmentace** | umělé rozšíření dat transformacemi (zrcadlení, jas, stín…) |
| **Backpropagation** | výpočet gradientů od výstupu ke vstupu řetízkovým pravidlem |
| **Baseline** | jednoduché referenční řešení pro srovnání (u nás CV kontrast) |
| **Batch** | skupina vzorků pro jeden krok optimizace (u nás 64) |
| **BatchNorm** | normalizace aktivací v rámci batche, stabilizuje trénink |
| **BCE** | binary cross-entropy, loss pro binární klasifikaci |
| **BF16** | 16bitový float se stejným exponentem jako FP32 (Google Brain, TPU) |
| **Bias (neuron)** | posun v neuronu. **Bias (ML)**: systematická chyba příliš jednoduchého modelu |
| **Black-hat** | morfologická operace: pixely tmavší než jejich okolí (CV detekce čáry) |
| **CNN** | konvoluční neuronová síť |
| **Confusion matrix** | tabulka TP / TN / FP / FN |
| **CUDA** | platforma NVIDIA pro výpočty na GPU |
| **cuDNN** | knihovna NVIDIA s optimalizovanými vrstvami neuronových sítí |
| **Data leakage** | únik informací z trénovacích dat do validace/testu, tedy falešně dobré metriky |
| **Distilace** | malý model (student) se učí od velkého (učitel) |
| **Dropout** | náhodné vypínání neuronů při tréninku (regularizace) |
| **Early stopping** | zastavit trénink (nebo vzít nejlepší epochu), když se validace nezlepšuje |
| **Edge AI** | inference přímo na zařízení u zdroje dat |
| **Engine (TensorRT)** | optimalizovaný model pro konkrétní GPU a verzi TensorRT |
| **Epocha** | jeden průchod celou trénovací sadou |
| **F1** | harmonický průměr precision a recall |
| **Feature map** | výstup konvolučního filtru |
| **Fine-tuning** | dotrénování předtrénovaného modelu na vlastní úlohu |
| **FP16 / FP32** | 16/32bitová čísla s plovoucí čárkou |
| **FPGA** | programovatelné hradlové pole |
| **Generalizace** | schopnost fungovat na nových, neviděných datech |
| **GDDR / HBM** | grafická paměť / 3D vrstvená paměť s obří propustností |
| **Gradient** | vektor derivací loss podle vah, ukazuje směr růstu |
| **Huber / SmoothL1** | loss: kvadratická pro malé chyby, lineární pro velké |
| **Hystereze** | jiný práh pro zapnutí a vypnutí (0,7 / 0,4), proti cukání |
| **Inference** | použití natrénovaného modelu (bez učení) |
| **Kernel (CUDA)** | funkce spuštěná paralelně mnoha vlákny GPU |
| **Kvantizace** | snížení přesnosti čísel (FP32 → FP16/INT8) |
| **Learning rate** | velikost kroku optimizace |
| **Logit** | výstup sítě před sigmoidou nebo softmaxem |
| **LSTM** | rekurentní síť s paměťovou buňkou a branami |
| **MAE / MSE / RMSE** | průměrná absolutní / kvadratická chyba / její odmocnina |
| **Mixed precision** | výpočty v FP16/BF16 a master váhy v FP32 |
| **MPS** | Metal Performance Shaders, GPU backend PyTorch na Macu |
| **Multi-task** | jedna síť řeší víc úloh najednou |
| **NPU** | akcelerátor neuronových sítí v mobilních SoC |
| **NVLink / NVSwitch** | rychlé propojení GPU ↔ GPU |
| **NVMe** | protokol pro SSD na PCIe (mnoho hlubokých front) |
| **OneCycleLR** | scheduler: warmup nahoru, pak kosinově dolů |
| **ONNX** | otevřený formát pro přenos modelů mezi frameworky |
| **Opset** | verze sady operací ONNX (u nás 11 kvůli TensorRT 7.1) |
| **Overfitting** | model si pamatuje trénovací data, na nových selhává |
| **PD regulátor** | řízení podle chyby (P) a její změny (D) |
| **Pipelining** | překrývání fází zpracování instrukcí v CPU |
| **pos_weight** | váha pozitivní třídy v BCE (proti nevyváženosti) |
| **Precision / Recall** | správnost pozitivních předpovědí / podíl zachycených pozitiv |
| **Pruning** | odstranění nevýznamných vah |
| **ResNet** | síť s reziduálními (skip) spoji |
| **ROC / AUC** | křivka TPR vs. FPR / plocha pod ní |
| **ROCm** | otevřená GPU platforma AMD |
| **ROI** | region of interest, výřez obrazu, který zpracováváme |
| **Scheduler** | plán změny learning rate během tréninku |
| **Self-attention** | mechanismus Transformeru: každý prvek váží všechny ostatní |
| **SIMD / SIMT** | jedna instrukce na více dat / na více vláken |
| **SM** | streaming multiprocessor (blok CUDA jader) |
| **Softmax** | převod logitů na pravděpodobnosti se součtem 1 |
| **Systolické pole** | mřížka násobiček v TPU, kterou protékají data |
| **TensorRT** | optimalizátor a runtime NVIDIA pro inferenci |
| **Transfer learning** | využití vah naučených na jiné úloze |
| **TPU** | ASIC Googlu na tenzorové operace |
| **Underfitting** | model je moc jednoduchý nebo nedoučený |
| **Validační sada** | data pro výběr modelu a hyperparametrů |
| **Vanishing gradient** | gradient v hlubokých vrstvách zmizí, učení se zastaví |
| **Warp** | 32 vláken vykonávaných naráz na GPU NVIDIA |
| **Watchdog** | pojistka, která zastaví auto, když nepřijde povel nebo snímek |
| **Weight decay** | postupné zmenšování vah (L2 regularizace) |
