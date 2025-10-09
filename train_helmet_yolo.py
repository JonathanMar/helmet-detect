import torch

print(f"Versão do PyTorch: {torch.__version__}")
print(f"CUDA disponível no PyTorch: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Contagem de GPUs: {torch.cuda.device_count()}")
    print(f"Nome da GPU (device=0): {torch.cuda.get_device_name(0)}")
from ultralytics import YOLO

# Carrega o modelo YOLO11s pré-treinado
model = YOLO("yolo11s.pt")

# Treina o modelo no dataset de capacetes
model.train(
    data="helmet_dataset.yaml",  # Caminho para o dataset YAML
    epochs=100,                  # Número de épocas
    imgsz=640,                   # Tamanho da imagem
    batch=24,                    # Tamanho do batch
    name="helmet_yolo11s_v2",    # Nome do experimento
    patience=50,                 # Early stopping
    device=0,                    # Use GPU (0) ou CPU (cpu)
    workers=8,                   # Paralelismo na leitura de dados
    optimizer="AdamW",           # Otimizador mais estável para datasets reais
    lr0=0.001,                   # Taxa de aprendizado inicial
    augment=True,                # Aumentação automática
    cos_lr=True,                 # Scheduler com variação cossenoidal
)