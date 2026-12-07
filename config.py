"""
config.py — Configuração central do treino do Helmet Detector (YOLO11s).

Os valores abaixo são os usados no treino publicado na release v1.0.0
(runs/detect/helmet_yolo11s/args.yaml). O caminho do dataset pode ser
sobrescrito pela variável de ambiente HELMET_DATASET.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ─── Dataset ──────────────────────────────────────────────────────────────────
# Estrutura esperada: <DATASET_DIR>/{images,labels}/{train,valid,test}
DATASET_DIR = Path(os.environ.get("HELMET_DATASET", BASE_DIR / "dataset"))
DATA_YAML = BASE_DIR / "helmet_dataset.yaml"
CLASSES = {0: "BikesHelmets", 1: "BikesNoHelmets"}
TARGET_CLASS_ID = 1  # sem capacete (infração)

# Lista do teste limpo (gerada por make_clean_test.py)
CLEAN_TEST_LIST = BASE_DIR / "splits" / "test_clean.txt"

# ─── Modelo / treino ─────────────────────────────────────────────────────────
MODEL = "yolo11s.pt"
RUNS_DIR = "runs/detect"
NAME = "helmet_yolo11s"

EPOCHS = 100
IMGSZ = 640
BATCH = 16
PATIENCE = 50
DEVICE = 0
WORKERS = 8
OPTIMIZER = "AdamW"
LR0 = 0.001
COS_LR = True
SEED = 0
