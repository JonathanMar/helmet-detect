"""
export_model.py — Exporta o modelo treinado.

Uso:
    python export_model.py                          # ONNX 640x640 (usado no VisioVia)
    python export_model.py --format coreml          # Core ML (iOS/macOS)

Contrato do ONNX: entrada "images" [1, 3, 640, 640] RGB normalizado 0-1 com
letterbox (pad 114); saída "output0" [1, 6, 8400] = (cx, cy, w, h, score_c0, score_c1)
em pixels da entrada. NMS fica a cargo de quem consome o modelo.
"""

from __future__ import annotations

import argparse

from ultralytics import YOLO

import config as cfg


def main() -> None:
    p = argparse.ArgumentParser(description="Exporta o detector de capacete.")
    p.add_argument("--model", default=str(cfg.BASE_DIR / cfg.RUNS_DIR / cfg.NAME / "weights" / "best.pt"))
    p.add_argument("--format", default="onnx", choices=["onnx", "coreml"])
    p.add_argument("--imgsz", type=int, default=cfg.IMGSZ)
    args = p.parse_args()

    model = YOLO(args.model)
    if args.format == "onnx":
        path = model.export(format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False)
    else:
        path = model.export(format="coreml", imgsz=args.imgsz, int8=True)
    print(f"✅ Exportado: {path}")


if __name__ == "__main__":
    main()
