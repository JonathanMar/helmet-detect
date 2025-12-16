# Helmet_detect

**Helmet_detect** é um sistema automático de detecção de capacetes em motociclistas, implementado com visão computacional e o modelo **YOLOv11**. O objetivo principal é identificar automaticamente, em imagens ou fluxos de vídeo, motociclistas que usam ou não capacete. O sistema suporta processamento em tempo real e geração de relatórios estruturados.

Este projeto foi desenvolvido como parte da especificação técnica do produto **HelmetVision** e visa facilitar a fiscalização e apoio à segurança viária.

## 🔍 Visão Geral

- **Detecção em tempo real:** suporte a câmeras IP e vídeo ao vivo.  
- **Inferência automática:** utiliza modelo treinado YOLOv11 com bounding boxes, classes e probabilidade de confiança.  
- **Exportação de resultados:** relatórios com marcação temporal e imagens de evidência.  
- **Modularidade:** arquitetura dividida em módulos de processamento de vídeo, inferência e interface de visualização.

---

## 🧠 Funcionalidades Principais

- Detectar motociclistas **com capacete** e **sem capacete** em imagens e vídeos.  
- Interface para **upload** e análise de vídeos e imagens.  
- **Processamento em tempo real** com latência controlada por frame.  
- **Visualização de detecções** com bounding boxes e níveis de confiança.  
- Exportação de **relatórios detalhados** com evidências.  
- Registro de **logs de desempenho** do modelo.

---

## 📦 Tecnologias Utilizadas

| Camada | Tecnologia |
|--------|------------|
| Visão Computacional | Python + YOLOv11 |
| Backend | FastAPI ou Flask |
| Frontend | React ou HTML/Bootstrap |
| Banco de Dados | PostgreSQL ou MongoDB |
| Machine Learning | PyTorch + CUDA |
| Engenharia de Software | Git + GitHub |
| Diagramas | Draw.io / PlantUML |

---

## 🚀 Requisitos

Antes de começar, certifique-se de ter:

- Python 3.10 ou superior  
- Ambiente com GPU e drivers NVIDIA compatíveis (CUDA 11+)  
- Frameworks de visão computacional (PyTorch, Ultralytics)  
- Gerenciador de pacotes (pip ou conda)

---

## 🛠 Instalação

### 1. Clonar repositório

```bash
git clone https://github.com/JonathanMar/Helmet_detect.git
cd Helmet_detect
