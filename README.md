<div align="center">

# 🏍️ Helmet Detector

### Sistema de detecção de capacetes em motociclistas em tempo real utilizando YOLOv11

Detecção automática de motociclistas utilizando e não utilizando capacete por meio de visão computacional e aprendizado profundo.

**Treinado com PyTorch e Ultralytics YOLO11, com exportação para ONNX (inferência em CPU) e Core ML. Usado como modelo de capacete do [VisioVia Intelligence](https://github.com/JonathanMar/visiovia-intelligence).**

<p>
  <a href="https://github.com/JonathanMar/helmet-detect/actions/workflows/ci.yml"><img src="https://github.com/JonathanMar/helmet-detect/actions/workflows/ci.yml/badge.svg"></a>
  <img src="https://img.shields.io/badge/Python-3.10–3.13-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/YOLOv11-Ultralytics-111F68?style=for-the-badge">
  <img src="https://img.shields.io/badge/CUDA-Enabled-76B900?style=for-the-badge&logo=nvidia&logoColor=white">
  <img src="https://img.shields.io/badge/ONNX-Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white">
  <img src="https://img.shields.io/badge/CoreML-Supported-blue?style=for-the-badge">
  <img src="https://img.shields.io/badge/release-v1.0.0-informational?style=for-the-badge">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge">
</p>

</div>

---

## ✨ Funcionalidades

- 🏍️ Detecção de motociclistas utilizando capacete
- 🚨 Detecção de motociclistas sem capacete
- ⚡ Inferência em tempo real com suporte a GPU
- 🧠 Treinamento utilizando YOLOv11 e PyTorch
- 📦 Exportação para ONNX (`helmet.onnx`, 640×640) e Core ML (.mlpackage)
- 🧪 Teste limpo sem vazamento do treino (`splits/test_clean.txt`)
- 🎯 Classificação baseada em score de confiança
- 📊 Geração de alertas de não conformidade
- 📸 Salvamento automático de evidências
- 🔍 Processamento de imagens, vídeos e diretórios completos
- 🔄 Conversão automática de anotações XML para YOLO

---

## 📌 Visão Geral

| Item | Detalhe |
|--------|--------|
| Tarefa | Object Detection |
| Modelo | YOLO11s |
| Framework | Ultralytics + PyTorch + CUDA |
| Classes | BikesHelmets / BikesNoHelmets |
| Exportação | ONNX / Core ML |
| Inferência | Tempo Real |
| Hardware | CPU ou GPU NVIDIA |

---

## 🗂️ Estrutura do Projeto

```text
helmet-detect/
├── config.py                # hiperparâmetros e caminhos (HELMET_DATASET)
├── train_helmet_yolo.py     # treino (valores da v1.0.0)
├── validate.py              # avaliação: val, test ou test_clean
├── make_clean_test.py       # gera splits/test_clean.txt (sem vazamento)
├── export_model.py          # exportação ONNX (padrão) ou Core ML
├── main.py                  # inferência em lote com alertas de não conformidade
├── xml_to_yolo_converter.py # Pascal VOC XML -> YOLO
├── helmet_dataset.yaml
├── requirements.txt
├── scripts/                 # setup.sh / setup.ps1 (instalação) e baixar_modelo.py (pesos + SHA-256)
├── tests/                   # testes (pytest)
├── splits/test_clean.txt    # 181 imagens de teste fora do treino/validação
└── docs/results/            # curvas e matriz de confusão da v1.0.0
```

Pesos, datasets e `runs/` não são versionados (ver `.gitignore`): os pesos ficam na [release v1.0.0](https://github.com/JonathanMar/helmet-detect/releases/tag/v1.0.0).

---

> **Limitações:** revocação de 62% no teste limpo (os alertas são estimativas por baixo); motos distantes, com
> menos de 48 px, não são avaliadas; em câmera de rua distante o mAP@50 cai para 19,8%; garupa e bonés confundem o
> modelo. Em CPU, cada imagem leva cerca de 0,1 s. Detalhes no
> [MODEL_CARD do VisioVia](https://github.com/JonathanMar/visiovia-intelligence/blob/main/docs/MODEL_CARD.md).

---

<a id="instalacao"></a>

## ⚙️ Instalação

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

---

<a id="dataset"></a>

## 🗃️ Dataset

União de 7 exportações do Roboflow ("Helmet Detector" v1, v2, v3, v7, "helmet" v1 e "Motor-cycle-helmet-detector" v2), com as classes padronizadas:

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

As exportações do Roboflow geram várias versões aumentadas da mesma foto (sufixo `.rf.<hash>`), e algumas fotos do teste também estão no treino ou na validação. Por isso o teste completo superestima o modelo. O `make_clean_test.py` mantém só as imagens de teste cuja foto original (pelo nome e pelo MD5) não aparece em `train`/`valid`, uma por foto original: **181 de 361**.

```bash
HELMET_DATASET=/caminho/do/dataset python make_clean_test.py
```

| ID | Classe |
|---|---|
| 0 | BikesHelmets (com capacete) |
| 1 | BikesNoHelmets (sem capacete) |

---

## 🔄 Conversão XML → YOLO

Para converter anotações Pascal VOC XML para o formato YOLO:

```bash
python xml_to_yolo_converter.py
```

Classes utilizadas:

```python
classes = [
    "With Helmet",
    "Without Helmet"
]
```

---

<a id="treinamento"></a>

## 🧠 Treinamento

```bash
HELMET_DATASET=/caminho/do/dataset python train_helmet_yolo.py
```

Hiperparâmetros da v1.0.0 (em `config.py`):

| Parâmetro | Valor |
|---|---|
| Modelo base | YOLO11s (`yolo11s.pt`, COCO) |
| Épocas | 100 (patience 50) |
| Batch | 16 |
| Imagem | 640×640 |
| Otimizador | AdamW, lr0 0.001, cosine LR |
| Aumentação | padrão Ultralytics (mosaic, HSV, flip, scale 0.5) |
| Seed | 0 (determinístico) |
| Hardware | NVIDIA RTX 2060 SUPER (CUDA) |

A melhor época (fitness = 0,1·mAP50 + 0,9·mAP50-95 na validação) foi a **68**.

---

<a id="resultados"></a>

## 📈 Resultados (v1.0.0)

```bash
python validate.py --model modelos/best.pt --split test_clean   # números oficiais
python validate.py --model modelos/best.pt --split val
```

| Conjunto | Modelo | Precisão | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **Teste limpo (181)** | `helmet.onnx` | **72,4%** | **62,0%** | **66,3%** | **34,8%** |
| Teste limpo (181) | `best.pt` | 76,3% | 63,3% | 66,8% | 35,1% |
| Validação (563) | `best.pt` | 82,3% | 73,5% | 77,5% | 43,4% |

Por classe, no teste limpo (`helmet.onnx`):

| Classe | mAP50 | mAP50-95 |
|---|---|---|
| BikesHelmets (com capacete) | 48,3% | 22,7% |
| BikesNoHelmets (sem capacete) | 84,2% | 46,9% |

> A validação foi usada para escolher a melhor época, por isso é otimista. Os números do teste limpo são os que devem ser citados. O modelo é bem melhor na classe-alvo (sem capacete, mAP50 84,2%) do que em "com capacete" (48,3%).

<p align="center">
  <img src="docs/results/results.png" width="90%"><br>
  <img src="docs/results/confusion_matrix_normalized.png" width="45%">
  <img src="docs/results/BoxPR_curve.png" width="45%">
</p>

---

<a id="inferencia"></a>

## 🚀 Inferência

Executar:

```bash
python main.py
```

Fluxo executado:

1. Carrega o modelo treinado
2. Detecta automaticamente GPU ou CPU
3. Processa imagens do diretório configurado
4. Detecta motociclistas sem capacete
5. Gera alertas de não conformidade
6. Salva imagens anotadas

### Exemplo de saída

```text
--- RESULTADOS DA ANALISE DE CONFORMIDADE ---

⚠️ 12 Detecções de 'Sem Capacete' encontradas!

[ALERTA]
Imagem: moto_001.jpg
Confiança: 0.943
BBOX: [120, 85, 312, 410]

[ALERTA]
Imagem: moto_002.jpg
Confiança: 0.918
BBOX: [95, 74, 285, 398]
```

---

## 📊 Classes Monitoradas

```python
CLASSES = {
    0: "BikesHelmets",
    1: "BikesNoHelmets"
}
```

Classe alvo para fiscalização:

```python
TARGET_CLASS_ID = 1
```

---

<a id="exportacao"></a>

## 📦 Exportação (ONNX e Core ML)

```bash
python export_model.py                    # ONNX 640×640 -> best.onnx
python export_model.py --format coreml    # Core ML (iOS/iPadOS/macOS)
```

Contrato do ONNX (o mesmo do `helmet.onnx` da release, usado no VisioVia):

| | Valor |
|---|---|
| Entrada | `images` `[1, 3, 640, 640]`, RGB, 0–1, letterbox com pad 114 |
| Saída | `output0` `[1, 6, 8400]` = `cx, cy, w, h, score_BikesHelmets, score_BikesNoHelmets` (pixels da entrada) |
| Pós-processamento | limiar de confiança (0,40 no VisioVia) + NMS (não incluso no grafo) |

---

## 🎯 Aplicações

* Fiscalização eletrônica
* Segurança viária
* Smart Cities
* Sistemas ITS
* Monitoramento urbano
* Rodovias inteligentes
* Edge AI
* Câmeras de trânsito
* Análise automática de conformidade

---

## 🛠️ Tecnologias Utilizadas

| Categoria           | Tecnologia     |
| ------------------- | -------------- |
| Linguagem           | Python         |
| Deep Learning       | PyTorch        |
| Detecção de Objetos | YOLOv11        |
| Framework           | Ultralytics    |
| Aceleração          | CUDA           |
| Exportação          | Core ML        |
| Anotação            | Pascal VOC XML |
| Dataset             | YOLO Format    |
| Versionamento       | Git + GitHub   |

---

## 🔗 Projetos relacionados

- [VisioVia Intelligence](https://github.com/JonathanMar/visiovia-intelligence): a plataforma que usa este modelo,
  com a [monografia, os slides e os dados da pesquisa](https://github.com/JonathanMar/visiovia-intelligence/tree/main/docs/tcc).
  Nos vídeos de campo do TCC (cenas encenadas), 94 de 97 alertas de "sem capacete" foram confirmados (96,9%).
- [seatbelt-training](https://github.com/JonathanMar/seatbelt-training): o detector de cinto (YOLOv8n) do mesmo trabalho.

Contribuições: veja o [CONTRIBUTING.md](CONTRIBUTING.md). Mudanças por versão: [CHANGELOG.md](CHANGELOG.md).

---

## 📚 Como citar

Use o botão **"Cite this repository"** do GitHub ou o [CITATION.cff](CITATION.cff). A citação preferida é a da
monografia do TCC.

---

## 📄 Licença

Código sob a licença MIT: veja o arquivo [LICENSE](LICENSE).

> Os pesos derivam de modelos pré-treinados da Ultralytics (YOLO11, licença AGPL-3.0); o uso dos pesos segue os termos da Ultralytics. Os datasets pertencem aos respectivos autores no Roboflow Universe.

---

## 🏁 Conclusão

O Helmet Detector utiliza YOLOv11 para identificar motociclistas com e sem capacete em imagens e vídeos. O sistema oferece treinamento personalizado, inferência em tempo real, exportação para ONNX e Core ML e suporte a aceleração por GPU, sendo adequado para aplicações de fiscalização automática, monitoramento urbano e sistemas inteligentes de transporte.
