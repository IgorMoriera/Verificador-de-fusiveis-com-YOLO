"""Converte as fotos reais da caixa (.DNG que na verdade são JPEG de iPhone) em JPEG comum.

Uso:
    python prep_box_photos.py <pasta_com_os_DNG> <pasta_saida> [<folha_de_contato.jpg>]

Aplica a orientação EXIF (para a foto ficar em pé como foi tirada) e salva em qualidade 95.
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

from imgio import imwrite


def main(src, dst, sheet=None):
    os.makedirs(dst, exist_ok=True)
    thumbs = []
    for f in sorted(os.listdir(src)):
        if not f.lower().endswith((".dng", ".jpg", ".jpeg")):
            continue
        im = Image.open(os.path.join(src, f))
        before = im.size
        im = ImageOps.exif_transpose(im).convert("RGB")
        out = os.path.join(dst, os.path.splitext(f)[0] + ".jpg")
        im.save(out, quality=95)
        print(f"{f}: {before} -> {im.size}")
        t = np.array(im)[..., ::-1]
        k = 300 / t.shape[1]
        t = cv2.resize(t, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cv2.putText(t, os.path.splitext(f)[0], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        pad = np.zeros((420, 300, 3), np.uint8)
        pad[:t.shape[0], :t.shape[1]] = t[:420]
        thumbs.append(pad)
    if sheet and thumbs:
        while len(thumbs) % 4:
            thumbs.append(np.zeros_like(thumbs[0]))
        imwrite(sheet, np.vstack([np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
