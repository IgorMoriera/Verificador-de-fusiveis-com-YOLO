"""Troca fusíveis DIGITALMENTE dentro das fotos reais: cria configurações novas com luz e fundo reais.

Uso: python swap_augment.py <pasta_images> <pasta_labels> <pasta_saida> [--n 20] [--seed 0]

Para cada foto, alguns slots recebem o recorte de outro slot da mesma coluna (mesma perspectiva) e o rótulo
acompanha. Fotos de validação/teste nunca geram imagens de treino: vão para swap_val e swap_test.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from imgio import imread, imwrite

VAL = {"IMG_2489", "IMG_2495"}                # fotos reais para escolher o melhor modelo
TEST = {"IMG_2498", "IMG_2499", "IMG_2500"}  # fotos reais reservadas para a nota final
EMPTY = 7


def split_of(stem):
    return "test" if stem in TEST else "val" if stem in VAL else "train"


def swap(img, labels, rng):
    """labels: lista de [classe, cx, cy, w, h] normalizados. Devolve (imagem nova, rótulos novos)."""
    H, W = img.shape[:2]
    out, new = img.copy(), [list(l) for l in labels]

    def rect(l):
        x, y, w, h = l[1] * W, l[2] * H, l[3] * W, l[4] * H
        return int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)

    for i in rng.choice(len(labels), size=int(rng.integers(8, max(9, len(labels) // 2))), replace=False):
        cls, cx, _, w, _ = labels[i]
        donors = [l for l in labels if l[0] != cls and abs(l[1] - cx) < 0.6 * w]  # mesma coluna
        if cls != EMPTY and rng.random() < 0.15:  # "fusível faltando", mesmo em coluna sem slot vazio
            donors = [l for l in labels if l[0] == EMPTY] or donors
        if not donors:
            continue
        donor = donors[rng.integers(len(donors))]
        x0, y0, x1, y1 = rect(labels[i])
        a0, b0, a1, b1 = rect(donor)
        patch = cv2.resize(img[b0:b1, a0:a1], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        feather = max((x1 - x0) // 25, 2)
        mask = np.zeros(patch.shape[:2], np.float32)
        mask[feather:-feather, feather:-feather] = 1
        mask = cv2.GaussianBlur(mask, (0, 0), feather)[..., None]
        out[y0:y1, x0:x1] = (patch * mask + out[y0:y1, x0:x1] * (1 - mask)).astype(np.uint8)
        new[i][0] = donor[0]
    return out, new


def read_labels(path):
    return [[int(r[0]), *map(float, r[1:5])] for r in (l.split() for l in Path(path).read_text().splitlines()) if r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("labels")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=20, help="variações por foto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    count = {"swap": 0, "swap_val": 0, "swap_test": 0}
    for photo in sorted(Path(a.images).glob("*.jpg")):
        img, labels = imread(photo), read_labels(Path(a.labels) / (photo.stem + ".txt"))
        split = {"train": "swap", "val": "swap_val", "test": "swap_test"}[split_of(photo.stem)]
        for sub in ("images", "labels"):
            (Path(a.out) / sub / split).mkdir(parents=True, exist_ok=True)
        for k in range(a.n):
            new_img, new_labels = swap(img, labels, rng)
            stem = f"{photo.stem}_s{k:02d}"
            imwrite(Path(a.out) / "images" / split / f"{stem}.jpg", new_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (Path(a.out) / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in new_labels))
            count[split] += 1
    print(count)


if __name__ == "__main__":
    main()
