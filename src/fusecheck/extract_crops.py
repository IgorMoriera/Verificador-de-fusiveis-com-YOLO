"""Recorta o corpo de cada fusível das fotos de estúdio (fundo branco / fundo preto).

Uso:
    python extract_crops.py <pasta_referencias> <pasta_saida> [<folha_de_conferencia.jpg>]

Entrada : Fusivel_<A>_FundoBranco.jpg / Fusivel_<A>_FundoPreto.jpg  (um fusível por foto)
Saída   : <pasta_saida>/<classe>/<arquivo>.png  (retângulo endireitado, cantos arredondados, RGBA)

Por que cor Lab e não GrabCut: a sombra do fusível é CINZA (sem croma), o fusível é colorido
ou, no caso do 5A, bem mais escuro que a sombra. No Lab separamos "claridade" de "cor", então
dá para ignorar a sombra. As fotos com garra (SemFundo) são ignoradas: o fundo não é uniforme.
"""
import math
import os
import re
import sys

import cv2
import numpy as np

from imgio import imread, imwrite

CLASS_BY_AMP = {
    "5": "fuse_5A", "7,5": "fuse_7_5A", "10": "fuse_10A", "15": "fuse_15A",
    "20": "fuse_20A", "25": "fuse_25A", "30": "fuse_30A",
}
WORK = 1000          # lado maior da imagem de trabalho
SHRINK = (0.93, 0.88)  # fração (largura, altura) mantida: tira borda borrada e as pernas do fusível
TARGET_AR = 2.6        # largura/altura da face superior de um mini-fusível


def fuse_mask(img, white_bg):
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    h, w = L.shape
    border = np.zeros((h, w), bool)
    border[:h // 8] = border[-h // 8:] = True
    border[:, :w // 8] = border[:, -w // 8:] = True
    Lb, ab, bb = (float(np.median(x[border])) for x in (L, a, b))
    chroma = np.hypot(a - ab, b - bb)
    m = ((chroma > 14) | (L < Lb - 38)) if white_bg else ((L > Lb + 14) | (chroma > 20))
    m = m.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab_img, stats, cent = cv2.connectedComponentsWithStats(m)
    best, best_area = None, 0
    for i in range(1, n):  # maior componente cujo centro fica na região central da foto
        cx, cy = cent[i]
        if w * 0.25 < cx < w * 0.75 and h * 0.25 < cy < h * 0.75 and stats[i, cv2.CC_STAT_AREA] > best_area:
            best, best_area = i, stats[i, cv2.CC_STAT_AREA]
    return None if best is None else (lab_img == best).astype(np.uint8) * 255


def deskewed_rect(img, mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    (cx, cy), (rw, rh), _ = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(((cx, cy), (rw, rh), _))
    edges = [box[(i + 1) % 4] - box[i] for i in range(4)]
    longest = max(edges, key=lambda e: np.hypot(*e))
    theta = math.degrees(math.atan2(longest[1], longest[0]))
    theta = (theta + 90) % 180 - 90                     # -> (-90, 90], aresta longa ~horizontal
    w, h = max(rw, rh), min(rw, rh)
    M = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
    rot = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC)
    cw, ch = int(w * SHRINK[0]), int(h * SHRINK[1])
    x0, y0 = int(cx - cw / 2), int(cy - ch / 2 - h * 0.02)
    return rot[max(y0, 0):y0 + ch, max(x0, 0):x0 + cw], theta


def rounded_alpha(h, w, r_frac=0.10):
    m = np.zeros((h, w), np.uint8)
    r = int(min(h, w) * r_frac)
    cv2.rectangle(m, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(m, (cx, cy), r, 255, -1)
    return cv2.GaussianBlur(m, (3, 3), 0)


def main(src, dst, sheet=None):
    thumbs = []
    for f in sorted(os.listdir(src)):
        m = re.match(r"Fusivel_([\d,]+)A_(FundoBranco|FundoPreto)\.jpg$", f)
        if not m:
            continue
        cls = CLASS_BY_AMP[m.group(1)]
        img = imread(os.path.join(src, f))
        s = WORK / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        mask = fuse_mask(img, white_bg=(m.group(2) == "FundoBranco"))
        if mask is None:
            print("FALHOU", f)
            continue
        crop, theta = deskewed_rect(img, mask)
        if crop.size == 0:
            print("FALHOU (recorte vazio)", f)
            continue
        # fica só a face superior (a que se vê na caixa): proporção ~2,6:1.
        # Nas fotos de fundo branco a câmera estava inclinada e entrou a parede frontal + sombra, que ficam
        # embaixo (cortamos por cima); nas de fundo preto o excesso é uma faixa de fundo no topo.
        h0, w0 = crop.shape[:2]
        want = int(w0 / TARGET_AR)
        if h0 > want * 1.08:
            crop = crop[:want] if m.group(2) == "FundoBranco" else crop[h0 - want:]
        rgba = np.dstack([crop, rounded_alpha(*crop.shape[:2])])
        os.makedirs(os.path.join(dst, cls), exist_ok=True)
        imwrite(os.path.join(dst, cls, f.replace(".jpg", ".png")), rgba)
        print(f"{f}: {rgba.shape[1]}x{rgba.shape[0]}  inclinação corrigida {theta:.1f}°")
        k = min(250 / rgba.shape[1], 150 / rgba.shape[0])
        t = cv2.resize(rgba, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        bg = np.full((170, 260, 3), 90, np.uint8)
        al = t[..., 3:4] / 255.0
        oy, ox = 18 + (150 - t.shape[0]) // 2, (260 - t.shape[1]) // 2
        bg[oy:oy + t.shape[0], ox:ox + t.shape[1]] = (t[..., :3] * al + bg[oy:oy + t.shape[0], ox:ox + t.shape[1]] * (1 - al)).astype(np.uint8)
        cv2.putText(bg, f[8:-4], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        thumbs.append(bg)
    if sheet and thumbs:
        while len(thumbs) % 4:
            thumbs.append(np.zeros_like(thumbs[0]))
        imwrite(sheet, np.vstack([np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
