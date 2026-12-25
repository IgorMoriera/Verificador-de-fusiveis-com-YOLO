"""Detecção de fusíveis por cor e forma (pré-rotulação) numa foto da caixa real.

Não é o modelo final: é um "chute inicial" que depois um humano corrige. Serve para gerar rótulos
YOLO em minutos em vez de desenhar ~1.000 caixas à mão.

Funciona em 3 passos:
  1. Máscara "parece fusível": claro o bastante e com cor, mas NÃO é o plástico preto-azulado da caixa
     (matiz ~100 com saturação baixa) nem papelão (fora da região de interesse, ROI).
  2. Componentes conectados -> caixas. Caixas altas demais (vários fusíveis colados) são cortadas nos "vales"
     escuros entre eles.
  3. Cada caixa recebe a classe pela cor mediana (matiz/saturação/valor).
"""
import cv2
import numpy as np

CLASSES = ["fuse_5A", "fuse_7_5A", "fuse_10A", "fuse_15A", "fuse_20A", "fuse_25A", "fuse_30A", "empty_slot"]
WORK_SCALE = 1 / 3  # as fotos têm 3024x4032; trabalhamos em 1008x1344


def fuse_mask(hsv):
    H, S, V = (hsv[..., i].astype(np.int16) for i in range(3))
    bright = V >= 80
    warm = ((H <= 40) | (H >= 160)) & (S >= 40) & (V >= 55)  # vermelho, marrom, bege, limão (marrons escuros: V baixo)
    green = (H > 40) & (H < 95) & (S >= 80)               # verde (30A)
    blue = (H >= 100) & (H <= 125) & (S >= 110) & (V >= 100)  # azul (15A): saturação alta separa do plástico
    m = (((bright & (green | blue)) | warm)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 13), np.uint8))  # fecha o buraco dos dígitos brancos
    return m


def classify_hsv(H, S, V):
    """Devolve (índice da classe, confiança 0-1) a partir da cor mediana."""
    if H >= 160 or H <= 6:                       # vermelho / vinho
        return (2, min((S - 95) / 60, 1) * 0.5 + 0.5) if S >= 112 else (1, min((112 - S) / 40, 1) * 0.5 + 0.5)
    if 100 <= H <= 125 and S >= 110:
        return 3, 0.9
    if 30 <= H <= 48 and S >= 110:
        return 4, 0.9
    if 50 <= H <= 95 and S >= 80:
        return 6, 0.9
    if 6 < H < 40:                               # bege-acinzentado (5A) x creme (25A): o brilho separa
        return (5, min((V - 120) / 40, 1) * 0.5 + 0.5) if V >= 120 else (0, min((120 - V) / 30, 1) * 0.5 + 0.5)
    return -1, 0.0


def find_blobs(img_bgr, roi=None):
    """roi = (x0, y0, x1, y1) em pixels da imagem ORIGINAL. Devolve lista de dicts em pixels originais."""
    im = cv2.resize(img_bgr, None, fx=WORK_SCALE, fy=WORK_SCALE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.2), cv2.COLOR_BGR2HSV)
    mask = fuse_mask(hsv)
    if roi is not None:
        keep = np.zeros_like(mask)
        x0, y0, x1, y1 = (int(v * WORK_SCALE) for v in roi)
        keep[y0:y1, x0:x1] = 255
        mask = cv2.bitwise_and(mask, keep)
    W = im.shape[1]
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    singles = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 0.035 * W <= w <= 0.11 * W and 0.017 * W <= h <= 0.06 * W and a > 0.5 * w * h:
            singles.append(h)
    hmed = float(np.median(singles)) if singles else 0.03 * W

    blobs = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w < 0.035 * W or w > 0.115 * W or h < 0.015 * W or a < 0.35 * w * h:
            continue
        pieces = [(y, y + h)]
        if h > 1.5 * hmed:                                   # vários fusíveis colados: corta nos vales
            prof = (lab[y:y + h, x:x + w] == i).sum(axis=1).astype(float)
            prof = np.convolve(prof, np.ones(3) / 3, mode="same")
            k = max(int(round((h + 0.3 * hmed) / (1.3 * hmed))), 2)
            cuts = [0]
            for j in range(1, k):                            # procura o vale perto da posição ideal
                ideal = int(j * h / k)
                lo, hi = max(ideal - int(0.25 * hmed), cuts[-1] + 4), min(ideal + int(0.25 * hmed), h - 4)
                cuts.append(lo + int(np.argmin(prof[lo:hi])) if hi > lo else ideal)
            cuts.append(h)
            pieces = [(y + cuts[j], y + cuts[j + 1]) for j in range(k)]
        for (ya, yb) in pieces:
            sub = (lab[ya:yb, x:x + w] == i)
            if sub.sum() < 0.3 * w * (yb - ya) or (yb - ya) < 0.015 * W:
                continue
            ys, xs = np.where(sub)
            bx0, bx1 = x + xs.min(), x + xs.max() + 1
            by0, by1 = ya + ys.min(), ya + ys.max() + 1
            px = hsv[ya:yb, x:x + w][sub]
            Hm, Sm, Vm = (int(np.median(px[:, c])) for c in range(3))
            cls, conf = classify_hsv(Hm, Sm, Vm)
            s = 1 / WORK_SCALE
            blobs.append({"box": (bx0 * s, by0 * s, bx1 * s, by1 * s), "cls": cls, "conf": conf,
                          "hsv": (Hm, Sm, Vm), "split": len(pieces) > 1})
    return blobs
