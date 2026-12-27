<div align="center">

# 🏍️ Helmet Detector

### Detecção de motociclistas sem capacete com YOLO11s

Código de treino, avaliação e exportação para ONNX do modelo de capacete usado no
**[VisioVia Intelligence](https://github.com/JonathanMar/visiovia-intelligence)**, Trabalho de Conclusão de Curso
em Ciência da Computação no IFSULDEMINAS, Campus Muzambinho.

[![CI](https://github.com/JonathanMar/helmet-detect/actions/workflows/ci.yml/badge.svg)](https://github.com/JonathanMar/helmet-detect/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/JonathanMar/helmet-detect)](https://github.com/JonathanMar/helmet-detect/releases/latest)
![Python](https://img.shields.io/badge/Python-3.10–3.13-3776AB?logo=python&logoColor=white)
![YOLO11s](https://img.shields.io/badge/YOLO11s-Ultralytics-111F68)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)](LICENSE)

[Começar](#começar) · [Resultados](#resultados) · [Treino](#treino) · [Exportação](#exportação-para-onnx) ·
[Como citar](#como-citar) · *English: YOLO11s motorcycle-helmet detector (training, clean-test evaluation and ONNX export).*

</div>

---

## O que é

Um detector de duas classes treinado com a biblioteca Ultralytics (YOLO11s), com exportação para ONNX (inferência em
CPU) e Core ML. É o modelo de capacete do VisioVia Intelligence.

| ID | Classe | Significado |
|---|---|---|
| 0 | `BikesHelmets` | motociclista **com** capacete |
| 1 | `BikesNoHelmets` | motociclista **sem** capacete (a infração) |

| Item | Detalhe |
|---|---|
| Modelo | YOLO11s |
| Entrada | 640×640 |
| Pesos | [release v1.0.0](https://github.com/JonathanMar/helmet-detect/releases/tag/v1.0.0): `best.pt` e `helmet.onnx`, com `SHA256SUMS.txt` |
| Exportação | ONNX (produção) e Core ML (iOS/iPadOS/macOS) |
| Uso pretendido | câmera de trânsito vendo a moto por inteiro; motos a menos de 48 px não são avaliadas |

> **Limitações:** revocação de 62% no teste limpo (os alertas são estimativas por baixo); motos distantes, com
> menos de 48 px, não são avaliadas; em câmera de rua distante o mAP@50 cai para 19,8%; garupa e bonés confundem o
> modelo. Em CPU, cada imagem leva cerca de 0,1 s. Detalhes no
> [MODEL_CARD do VisioVia](https://github.com/JonathanMar/visiovia-intelligence/blob/main/docs/MODEL_CARD.md).

## Começar

Precisa do Python 3.10 a 3.13. Os scripts criam o `.venv`, instalam o PyTorch e as dependências e baixam os pesos
da release (`helmet.onnx` e `best.pt`) para `modelos/`, conferindo o SHA-256.

**Linux / macOS**

```bash
git clone https://github.com/JonathanMar/helmet-detect.git
cd helmet-detect
./scripts/setup.sh            # GPU NVIDIA no Linux; use --cpu para um download bem menor
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/JonathanMar/helmet-detect.git
cd helmet-detect
.\scripts\setup.ps1           # só CPU; com placa NVIDIA: .\scripts\setup.ps1 -Cuda cu126
.\.venv\Scripts\Activate.ps1
```

Se o Windows bloquear o script, rode `powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1`. Se baixou o
repositório em ZIP, desbloqueie antes: `Get-ChildItem -Recurse | Unblock-File`.

**Testar numa foto**

```bash
yolo predict model=modelos/best.pt source=sua_foto.jpg         # resultado em runs/detect/predict/
python main.py                                                 # inferência em lote com alertas de não conformidade
```

Os pesos também podem ser baixados ou conferidos à parte: `python scripts/baixar_modelo.py` (ou `--conferir`).

O `helmet.onnx` é para produção com o ONNX Runtime (como no VisioVia). Evite rodá-lo pelo `yolo predict`: com o PyTorch e
o ONNX Runtime no mesmo processo, a detecção sai, mas o programa pode fechar com erro de memória.

<details>
<summary>Instalação manual (sem os scripts)</summary>

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch torchvision        # GPU: veja https://pytorch.org/get-started/locally/
pip install -r requirements.txt
python scripts/baixar_modelo.py
```

</details>

## Resultados

```bash
python validate.py --model modelos/best.pt --split test_clean   # números oficiais
python validate.py --model modelos/best.pt --split val
```

| Conjunto | Modelo | P | R | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| **Teste limpo (181 fotos inéditas)** | `helmet.onnx` | **72,4%** | **62,0%** | **66,3%** | **34,8%** |
| Teste limpo (181) | `best.pt` | 76,3% | 63,3% | 66,8% | 35,1% |
| Validação usada no treino (563) | `best.pt` | 82,3% | 73,5% | 77,5% (inflado) | 43,4% |

Por classe, no teste limpo (`helmet.onnx`): mAP@50 de **84,2% para "sem capacete"** e 48,3% para "com capacete".

**Cite o resultado do teste limpo.** A validação serviu para escolher a época e contém fotos que também aparecem no
treino, por isso sai otimista. O modelo é bem melhor na classe-alvo (sem capacete) do que em "com capacete".

<p align="center">
  <img src="docs/results/results.png" width="90%" alt="Curvas de perda e métricas ao longo do treino"><br>
  <img src="docs/results/confusion_matrix_normalized.png" width="45%" alt="Matriz de confusão normalizada na validação">
  <img src="docs/results/BoxPR_curve.png" width="45%" alt="Curva precisão-revocação na validação">
</p>

As figuras são da validação do treino (otimista, como explicado acima).

## Dataset

União de 7 exportações do Roboflow ("Helmet Detector" v1, v2, v3, v7, "helmet" v1 e "Motor-cycle-helmet-detector" v2),
com as classes padronizadas. As imagens pertencem aos respectivos autores no Roboflow Universe.

| Split | Imagens | Caixas BikesHelmets | Caixas BikesNoHelmets |
|---|---|---|---|
| train | 7.318 | 10.098 | 5.851 |
| valid | 563 | 815 | 395 |
| test | 361 | 491 | 275 |
| **test_clean** | **181** | **315** | **129** |

Estrutura esperada (aponte com `HELMET_DATASET=/caminho/do/dataset`):

```text
dataset/
├── images/{train,valid,test}/
└── labels/{train,valid,test}/
```

### Teste limpo (sem vazamento)

As exportações do Roboflow geram várias versões aumentadas da mesma foto (sufixo `.rf.<hash>`), e algumas fotos do
teste também estão no treino ou na validação. Por isso o teste completo superestima o modelo. O `make_clean_test.py`
mantém só as imagens de teste cuja foto original (pelo nome e pelo MD5) não aparece em `train`/`valid`, uma por foto
original: **181 de 361**.

```bash
HELMET_DATASET=/caminho/do/dataset python make_clean_test.py
```

### Conversão Pascal VOC XML → YOLO

Para anotações no formato Pascal VOC (classes `With Helmet` / `Without Helmet`):

```bash
python xml_to_yolo_converter.py
```

## Treino

```bash
HELMET_DATASET=/caminho/do/dataset python train_helmet_yolo.py
python validate.py --model runs/detect/.../weights/best.pt --split test_clean
```

| Parâmetro | Valor da v1.0.0 |
|---|---|
| Modelo base | YOLO11s (`yolo11s.pt`, COCO) |
| Épocas | 100, paciência 50 (melhor época 68) |
| Batch / imagem | 16 / 640 |
| Otimizador | AdamW, lr0 1e-3, cosseno |
| Aumentação | padrão Ultralytics (mosaic, HSV, flip, escala 0,5) |
| Seed | 0 (determinístico) |
| Hardware | NVIDIA RTX 2060 SUPER (CUDA) |

A melhor época (fitness = 0,1·mAP50 + 0,9·mAP50-95 na validação) foi a **68**.

## Exportação para ONNX

```bash
python export_model.py                    # ONNX 640×640
python export_model.py --format coreml    # Core ML (iOS/iPadOS/macOS)
```

O `helmet.onnx` da release foi exportado do `best.pt` da mesma release; as saídas dos dois coincidem.

| | Valor |
|---|---|
| Entrada | `images` `[1, 3, 640, 640]`, RGB, 0–1, letterbox com pad 114 |
| Saída | `output0` `[1, 6, 8400]` = `cx, cy, w, h, score_com_capacete, score_sem_capacete` (pixels da entrada) |
| Pós-processamento | limiar de confiança (0,40 no VisioVia) + NMS, fora do grafo |

Para usar no VisioVia, o arquivo entra como `models_local/helmet.onnx`; outros detectores podem ser acoplados
sem mudar o código, como explica o
[NOVOS_MODELOS.md](https://github.com/JonathanMar/visiovia-intelligence/blob/main/docs/NOVOS_MODELOS.md).

## Estrutura

```text
helmet-detect/
├── config.py                # hiperparâmetros e caminhos (HELMET_DATASET)
├── train_helmet_yolo.py     # treino (valores da v1.0.0)
├── validate.py              # avaliação: val, test ou test_clean
├── make_clean_test.py       # gera splits/test_clean.txt (sem vazamento)
├── export_model.py          # exportação ONNX (padrão) ou Core ML
├── main.py                  # inferência em lote com alertas de não conformidade
├── xml_to_yolo_converter.py # Pascal VOC XML -> YOLO
├── scripts/                 # setup.sh / setup.ps1 e baixar_modelo.py (pesos + SHA-256)
├── tests/                   # testes (pytest)
├── splits/test_clean.txt    # 181 imagens de teste fora do treino/validação
└── docs/results/            # curvas e matriz de confusão da v1.0.0
```

Pesos, datasets e `runs/` não são versionados (ver `.gitignore`): os pesos ficam na
[release v1.0.0](https://github.com/JonathanMar/helmet-detect/releases/tag/v1.0.0).

## Projetos relacionados

- [VisioVia Intelligence](https://github.com/JonathanMar/visiovia-intelligence): a plataforma que usa este modelo,
  com a [monografia, os slides e os dados da pesquisa](https://github.com/JonathanMar/visiovia-intelligence/tree/main/docs/tcc).
  Nos vídeos de campo do TCC (cenas encenadas), 94 de 97 alertas de "sem capacete" foram confirmados (96,9%).
- [seatbelt-training](https://github.com/JonathanMar/seatbelt-training): o detector de cinto (YOLOv8n) do mesmo trabalho.

## Contribuir

Veja o [CONTRIBUTING.md](CONTRIBUTING.md). Mudanças por versão no [CHANGELOG.md](CHANGELOG.md).

## Como citar

Use o botão **"Cite this repository"** do GitHub ou o [CITATION.cff](CITATION.cff). A citação preferida é a da
monografia do TCC.

## Licença

Código sob a licença [MIT](LICENSE). Os pesos derivam de modelos pré-treinados da Ultralytics (YOLO11, AGPL-3.0) e
seguem os termos dela. As imagens do dataset pertencem aos respectivos autores no Roboflow Universe.
