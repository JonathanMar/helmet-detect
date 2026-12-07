"""
make_clean_test.py — Gera a lista do "teste limpo" (sem vazamento do treino).

O dataset mesclado reúne exportações do Roboflow em que a mesma foto original
aparece em várias versões aumentadas (sufixo .rf.<hash>) e, às vezes, em splits
diferentes. O teste completo (361 imagens) contém cópias de fotos do treino e
da validação, o que infla as métricas. Este script mantém apenas imagens de
teste cuja foto original (nome sem prefixo da exportação e sem .rf.<hash>) e
cujo conteúdo (MD5) não aparecem em train/valid, com uma imagem por original.

Uso:
    python make_clean_test.py [--dataset CAMINHO] [--out splits/test_clean.txt]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import os
import re
from pathlib import Path

import config as cfg


def original_key(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"\.rf\.[0-9a-f]+$", "", stem)
    return stem.split("__", 1)[-1]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    p.add_argument("--out", type=Path, default=cfg.CLEAN_TEST_LIST)
    args = p.parse_args()
    d = args.dataset

    imgs = {s: sorted(f for f in os.listdir(d / "images" / s) if not f.endswith(".npy"))
            for s in ("train", "valid", "test")}
    seen_keys = {original_key(f) for s in ("train", "valid") for f in imgs[s]}
    seen_hash = {md5(d / "images" / s / f) for s in ("train", "valid") for f in imgs[s]}

    clean, kept = [], set()
    for f in imgs["test"]:
        k = original_key(f)
        if k in seen_keys or k in kept or md5(d / "images" / "test" / f) in seen_hash:
            continue
        kept.add(k)
        clean.append(f)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(clean) + "\n", encoding="utf-8")

    boxes = collections.Counter()
    for f in clean:
        for line in (d / "labels" / "test" / (os.path.splitext(f)[0] + ".txt")).read_text().splitlines():
            if line.strip():
                boxes[int(line.split()[0])] += 1
    print(f"teste completo: {len(imgs['test'])} | teste limpo: {len(clean)} -> {args.out}")
    print("caixas:", {cfg.CLASSES[c]: n for c, n in sorted(boxes.items())})


if __name__ == "__main__":
    main()
