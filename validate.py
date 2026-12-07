"""
validate.py — Avaliação do modelo nos splits do dataset.

Uso:
    python validate.py                              # teste limpo (recomendado)
    python validate.py --split val                  # validação (escolha da época)
    python validate.py --model helmet.onnx --split test_clean

Splits:
    val         images/valid — usado no treino para escolher a melhor época (otimista)
    test        images/test completo — contém cópias aumentadas de fotos do treino
    test_clean  splits/test_clean.txt — fotos fora do treino/validação (números oficiais)
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO

import config as cfg


def data_yaml_for(split: str) -> tuple[str, str]:
    data = yaml.safe_load(cfg.DATA_YAML.read_text(encoding="utf-8"))
    data["path"] = str(cfg.DATASET_DIR)
    if split == "test_clean":
        names = [n.strip() for n in cfg.CLEAN_TEST_LIST.read_text(encoding="utf-8").splitlines() if n.strip()]
        lst = Path(tempfile.gettempdir()) / "helmet_test_clean_paths.txt"
        lst.write_text("\n".join(str(cfg.DATASET_DIR / "images" / "test" / n) for n in names) + "\n")
        data["test"] = str(lst)
        split = "test"
    out = Path(tempfile.gettempdir()) / "helmet_dataset_val.yaml"
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return str(out), split


def main() -> None:
    p = argparse.ArgumentParser(description="Valida o detector de capacete.")
    p.add_argument("--model", default=str(cfg.BASE_DIR / cfg.RUNS_DIR / cfg.NAME / "weights" / "best.pt"))
    p.add_argument("--split", default="test_clean", choices=["val", "test", "test_clean"])
    p.add_argument("--imgsz", type=int, default=cfg.IMGSZ)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    data, split = data_yaml_for(args.split)
    m = YOLO(args.model, task="detect").val(data=data, split=split, imgsz=args.imgsz,
                                            device=args.device, plots=True,
                                            project=str(cfg.BASE_DIR / "runs" / "val"),
                                            name=f"{Path(args.model).stem}_{args.split}", exist_ok=True)
    print(f"\n{args.split}: P={m.box.mp:.3f}  R={m.box.mr:.3f}  mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")
    for i, c in enumerate(m.box.ap_class_index):
        print(f"  {cfg.CLASSES[int(c)]:15s} mAP50={m.box.ap50[i]:.3f}  mAP50-95={m.box.ap[i]:.3f}")


if __name__ == "__main__":
    main()
