import os
import torch
from ultralytics import YOLO
from typing import List, Dict, Any, Tuple

# --- 1. Configurações de Ambiente e Modelo ---

# Flag de visualização para depuração/teste
VISUALIZE_RESULTS = True 

# Defina as classes com base na ordem no seu helmet_dataset.yaml
CLASSES = {
    0: 'BikesHelmets',
    1: 'BikesNoHelmets'
}
TARGET_CLASS_ID = 1  # ID da classe que queremos monitorar (BikesNoHelmets)

# Caminhos do modelo e dados
# Usa o seu treino, se existir; senão, o best.pt da release (baixado por scripts/baixar_modelo.py).
MODEL_PATH = next((p for p in ('runs/detect/helmet_yolo11s/weights/best.pt', 'modelos/best.pt') if os.path.exists(p)),
                  'modelos/best.pt') 
SOURCE_DIR = 'data/test_images/'  # Diretório com imagens para inferência
OUTPUT_DIR = 'runs/inference_results/' # Diretório para salvar imagens com boxes (se VISUALIZE_RESULTS for True)
CONFIDENCE_THRESHOLD = 0.50 # Limiar de confiança para considerar uma detecção válida

# --- 2. Funções de Ajuda e Processamento ---

def load_model(path: str) -> YOLO:
    """Carrega o modelo YOLO a partir do caminho especificado."""
    try:
        model = YOLO(path)
        print(f"✅ Modelo carregado com sucesso: {path}")
        return model
    except Exception as e:
        print(f"❌ Erro ao carregar o modelo: {e}")
        raise

def check_device() -> str:
    """Verifica e retorna o dispositivo CUDA ou CPU para inferência."""
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"⚙️ Dispositivo de inferência selecionado: {device}")
    if device.startswith('cuda'):
        print(f"   Nome da GPU: {torch.cuda.get_device_name(0)}")
    return device

def process_detection_results(results: List[Any]) -> List[Dict[str, Any]]:
    """
    Processa os resultados brutos da inferência para extrair apenas as detecções 
    da classe alvo (BikesNoHelmets) que excedem o limiar de confiança.
    """
    processed_detections = []
    
    for r in results: # Itera sobre os resultados por imagem
        if not r.boxes: 
            continue

        filename = os.path.basename(r.path)
        
        # Extrai os dados relevantes dos tensores (PyTorch)
        # boxes.data contém [x1, y1, x2, y2, conf, cls]
        for *box, conf, cls in r.boxes.data:
            class_id = int(cls.item())
            confidence = conf.item()

            if class_id == TARGET_CLASS_ID and confidence >= CONFIDENCE_THRESHOLD:
                # A condição principal para automação: detecção de 'Sem Capacete'
                detection = {
                    "image": filename,
                    "class_name": CLASSES[class_id],
                    "confidence": f"{confidence:.3f}",
                    "bbox": [round(c.item()) for c in box], 
                    "status": "Não Conformidade Detectada"
                }
                processed_detections.append(detection)
                
    return processed_detections

# --- 3. Função Principal ---

def main():
    """
    Função principal que gerencia o fluxo de trabalho de inferência.
    """
    print("--- 🔬 Iniciando Serviço de Detecção de Capacete (YOLO) ---")
    
    # 3.1. Verificação de Pré-requisitos
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Erro: O arquivo do modelo não foi encontrado em: {MODEL_PATH}")
        return

    if not os.path.isdir(SOURCE_DIR) or not os.listdir(SOURCE_DIR):
        print(f"❌ Erro: O diretório de imagens de teste '{SOURCE_DIR}' está vazio ou não existe.")
        print("Adicione imagens de teste para execução.")
        return
        
    device = check_device()
    
    # 3.2. Carregamento do Modelo
    try:
        model = load_model(MODEL_PATH)
    except Exception:
        return

    # 3.3. Execução da Inferência
    print(f"\n▶️ Executando inferência em todas as imagens de {SOURCE_DIR}...")
    
    # Roda a inferência
    results = model(
        source=SOURCE_DIR, 
        imgsz=640, 
        conf=CONFIDENCE_THRESHOLD, 
        device=device,
        save=VISUALIZE_RESULTS,        # Salva a imagem com os boxes se a flag for True
        save_conf=VISUALIZE_RESULTS,   # Salva o score de confiança no label
        project=OUTPUT_DIR,            # Diretório de saída para visualização
        name='detections',             # Nome da subpasta dentro do OUTPUT_DIR
        exist_ok=True,                 # Permite sobrescrever execuções anteriores
        verbose=False
    )

    # 3.4. Processamento e Análise dos Resultados
    final_detections = process_detection_results(results)

    print("\n--- 📊 Resultados da Análise de Conformidade ---")
    
    if final_detections:
        print(f"⚠️ {len(final_detections)} Detecções de 'Sem Capacete' (Não Conformidade) encontradas!")
        
        # Simulação de disparo de Webhook para automação
        for det in final_detections:
            print(f"   [ALERTA] Imagem: {det['image']} | Confiança: {det['confidence']} | BBOX: {det['bbox']}")
            # AQUI: Inserir a lógica de chamada de API/Webhook (por exemplo, enviando o JSON 'det')
            
    else:
        print("✅ Nenhuma detecção de Não Conformidade (Sem Capacete) encontrada acima do limiar.")

    if VISUALIZE_RESULTS:
        print(f"\n📸 Resultados visuais salvos em: {os.path.join(OUTPUT_DIR, 'detections')}")
        
    print("\n--- ✅ Serviço de Detecção Concluído ---")

# --- 4. Ponto de Entrada Padrão (Verificação "main") ---

if __name__ == "__main__":
    """Este é o ponto de entrada padrão do Python. Confirma que o script 
    está sendo executado diretamente e não importado como um módulo."""
    main()