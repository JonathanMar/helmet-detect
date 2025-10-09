from ultralytics import YOLO

# Carrega o seu melhor modelo treinado
model = YOLO('runs/detect/helmet_yolo11s_v2/weights/best.pt')

# Exporta o modelo para o formato Core ML
# O 'int8' ou 'fp16' (precisão reduzida) é opcional, mas recomendado para mobile para aceleração
model.export(format='coreml', int8=True, simplify=True) 

print("✅ Modelo exportado para Core ML (mlpackage) com sucesso.")
# O arquivo será salvo na mesma pasta dos pesos, geralmente:
# 'runs/detect/helmet_yolo11s_v2/weights/best.mlpackage'