"""
train_helmet_yolo.py — Treino do detector de capacete (YOLO11s).

Uso:
    python train_helmet_yolo.py                       # hiperparâmetros da v1.0.0
    HELMET_DATASET=/caminho/dataset python train_helmet_yolo.py --epochs 50
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

import config as cfg


def resolved_data_yaml() -> str:
    """Copia o helmet_dataset.yaml apontando 'path' para DATASET_DIR."""
    data = yaml.safe_load(cfg.DATA_YAML.read_text(encoding="utf-8"))
    data["path"] = str(cfg.DATASET_DIR)
    tmp = Path(tempfile.gettempdir()) / "helmet_dataset_resolved.yaml"
    tmp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return str(tmp)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treina o YOLO11s de capacete.")
    p.add_argument("--model", default=cfg.MODEL)
    p.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    p.add_argument("--batch", type=int, default=cfg.BATCH)
    p.add_argument("--imgsz", type=int, default=cfg.IMGSZ)
    p.add_argument("--device", default=cfg.DEVICE if torch.cuda.is_available() else "cpu")
    p.add_argument("--name", default=cfg.NAME)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    model = YOLO(args.model)
    model.train(
        data=resolved_data_yaml(),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=cfg.PATIENCE,
        device=args.device,
        workers=cfg.WORKERS,
        optimizer=cfg.OPTIMIZER,
        lr0=cfg.LR0,
        cos_lr=cfg.COS_LR,
        seed=cfg.SEED,
        deterministic=True,
        project=str(cfg.BASE_DIR / cfg.RUNS_DIR),
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
