"""Leitura/escrita de imagens que funciona com acentos no caminho (Windows)."""
import os

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)


def imwrite(path, img, params=None):
    ext = os.path.splitext(str(path))[1]
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        raise IOError(f"não consegui codificar {path}")
    buf.tofile(str(path))
