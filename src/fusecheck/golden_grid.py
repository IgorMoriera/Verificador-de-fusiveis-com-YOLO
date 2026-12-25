"""Monta a GRADE DE SLOTS da foto-padrão (golden): uma lista de slots com posição e classe.

Por que grade e não só detecção por cor: os fusíveis escuros (5A, 7,5A) na sombra escapam do limiar de cor,
e os slots vazios não têm cor nenhuma. Mas a caixa é rígida: as colunas são retas, os slots têm passo regular.
Usamos os fusíveis que a detecção achou com segurança para AJUSTAR as retas/passos e preenchemos o resto.

Uso:
    python golden_grid.py <foto_golden.jpg> <saida.json> [<pasta_overlays>]

A classe de cada slot sai de uma amostragem de cor (palpite) e depois é CORRIGIDA por leitura humana
em configs/golden/<nome>_classes.yaml (ver --classes). Slots sem correção ficam marcados como "auto".
"""
import json
import os
import sys

import cv2
import numpy as np
import yaml

import prelabel
from imgio import imread, imwrite

# Parâmetros desta foto-padrão (IMG_2490). x_axis = x' (coordenada já corrigida da inclinação).
TILT = 0.026  # dx/dy medido a partir dos fusíveis detectados (1,5 graus)
COLUMNS = [
    # nome, x', faixa de y dos fusíveis detectados válidos, extras (slots acima/abaixo do 1º/último detectado)
    {"name": "c0", "x": 813, "yr": (450, 3700), "extra_top": 0, "extra_bot": 1},   # o último (10A escuro) escapa da cor
    {"name": "c1", "x": 1098, "yr": (380, 2900), "extra_top": 0, "extra_bot": 0},
    {"name": "c2", "x": 1384, "yr": (600, 2950), "extra_top": 0, "extra_bot": 0},
    # c3 (4ª coluna): quase toda vazia, lida à mão com régua: 14 cavidades de passo ~157,6 px + 2 fusíveis (25A, 10A).
    # Esses dois fusíveis ficam ~50 px "mais abaixo" que a grade das cavidades (paralaxe: estão mais altos que o plástico).
    {"name": "c3", "manual": True,
     "empties": {"y0": 406.5, "p": 157.6, "n": 14, "x0": 1738, "y_ref": 432, "tilt": 0.034, "w": 165, "h": 115},
     "fuses": [{"cx": 1777, "cy": 2700, "w": 236, "h": 125}, {"cx": 1760, "cy": 2860, "w": 236, "h": 125}]},
]
SLOT_W, SLOT_H = 196, 104   # usado só se a coluna não tiver tamanho medido
ROI = (720, 390, 1980, 4000)


def dedupe(blobs, min_dy=60):
    """Remove detecções duplicadas (mesmo fusível cortado em dois): fica a de maior área."""
    out = []
    for b in sorted(blobs, key=lambda b: -(b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])):
        cy = (b["box"][1] + b["box"][3]) / 2
        cx = (b["box"][0] + b["box"][2]) / 2
        if all(abs(cy - (o["box"][1] + o["box"][3]) / 2) > min_dy or abs(cx - (o["box"][0] + o["box"][2]) / 2) > 80 for o in out):
            out.append(b)
    return out


def fit_column(centres, yr, p_hint=150.0):
    pts = sorted((c for c in centres if yr[0] <= c[1] <= yr[1]), key=lambda c: c[1])
    ys = np.array([c[1] for c in pts])
    xs = np.array([c[0] for c in pts])
    dy = np.diff(ys)
    singles = dy[(dy > 0.75 * p_hint) & (dy < 1.3 * p_hint)]
    p = float(np.median(singles)) if len(singles) else p_hint
    k = [0]
    for d in dy:
        k.append(k[-1] + max(int(round(d / p)), 0))
    k = np.array(k)
    for _ in range(3):
        A = np.vstack([np.ones_like(k, dtype=float), k]).T
        (y0, p), *_ = np.linalg.lstsq(A, ys, rcond=None)
        k = np.round((ys - y0) / p).astype(int)
    resid = ys - (y0 + p * k)
    ax, bx = np.polyfit(ys, xs, 1) if len(ys) > 2 else (TILT, xs.mean() - TILT * ys.mean())
    return {"y0": float(y0), "p": float(p), "kmin": int(k.min()), "kmax": int(k.max()), "n_det": len(ys),
            "rms": float(np.sqrt(np.mean(resid ** 2))), "ax": float(ax), "bx": float(bx)}


def sample_class(hsv, mask, cx, cy):
    x0, x1 = int(cx - SLOT_W * 0.30), int(cx + SLOT_W * 0.30)
    y0, y1 = int(cy - SLOT_H * 0.28), int(cy + SLOT_H * 0.28)
    H, W = hsv.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return -1, 0.0, 0.0
    cover = float((mask[y0:y1, x0:x1] > 0).mean())
    if cover < 0.30:
        return 7, 0.6, cover
    px = hsv[y0:y1, x0:x1].reshape(-1, 3)
    px = px[(px[:, 1] >= 35) & (px[:, 2] >= 50)]
    if len(px) < 20:
        return 7, 0.5, cover
    cls, conf = prelabel.classify_hsv(*(int(np.median(px[:, c])) for c in range(3)))
    return cls, conf, cover


def main(img_path, out_json, out_dir=None, classes_yaml=None):
    img = imread(img_path)
    blobs = dedupe(prelabel.find_blobs(img, ROI))
    centres = [((b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2) for b in blobs]
    sizes = [(b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]) for b in blobs]
    xp = lambda c: c[0] - TILT * c[1]
    hsv_full = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 3), cv2.COLOR_BGR2HSV)
    mask_full = cv2.resize(prelabel.fuse_mask(cv2.resize(hsv_full, None, fx=prelabel.WORK_SCALE, fy=prelabel.WORK_SCALE)),
                           (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    overrides = {}
    if classes_yaml and os.path.exists(classes_yaml):
        raw = yaml.safe_load(open(classes_yaml, encoding="utf-8")) or {}
        for key, val in raw.items():                    # formato compacto: "c0: [classe_linha0, classe_linha1, ...]"
            for row, name in enumerate(val):
                overrides[f"{key}r{row}"] = name

    slots = []
    def add(ci, row, cx, cy, w, h, auto_cls=None):
        cls, conf, cover = sample_class(hsv_full, mask_full, cx, cy) if auto_cls is None else (auto_cls, 0.6, 0.0)
        sid, src = f"c{ci}r{row}", "auto"
        if sid in overrides:
            cls, conf, src = prelabel.CLASSES.index(overrides[sid]), 1.0, "lido"
        slots.append({"id": sid, "col": ci, "row": row, "cx": round(cx, 1), "cy": round(cy, 1), "w": int(w), "h": int(h),
                      "cls": int(cls), "conf": round(conf, 2), "cover": round(cover, 2), "src": src})

    for ci, col in enumerate(COLUMNS):
        if col.get("manual"):
            e = col["empties"]
            for r in range(e["n"]):
                cy = e["y0"] + e["p"] * r
                add(ci, r, e["x0"] + e["tilt"] * (cy - e["y_ref"]), cy, e["w"], e["h"], auto_cls=7)
            for j, fz in enumerate(col["fuses"]):
                add(ci, e["n"] + j, fz["cx"], fz["cy"], fz["w"], fz["h"])
            print(f"{col['name']}: manual -> {e['n'] + len(col['fuses'])} slots")
            continue
        sel = [i for i, c in enumerate(centres) if abs(xp(c) - col["x"]) < 120 and col["yr"][0] <= c[1] <= col["yr"][1]]
        f = fit_column([centres[i] for i in sel], col["yr"])
        w = float(np.median([sizes[i][0] for i in sel]))
        h = float(np.median([sizes[i][1] for i in sel]))
        kmin, kmax = f["kmin"] - col["extra_top"], f["kmax"] + col["extra_bot"]
        print(f"{col['name']}: detectados={f['n_det']} passo={f['p']:.1f} rms={f['rms']:.1f}px k={kmin}..{kmax} -> {kmax - kmin + 1} slots  (caixa {w:.0f}x{h:.0f})")
        for k in range(kmin, kmax + 1):
            cy = f["y0"] + f["p"] * k
            add(ci, k - kmin, f["ax"] * cy + f["bx"], cy, w, h)
    json.dump({"image": os.path.basename(img_path), "slots": slots}, open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("slots:", len(slots), "| por fonte:", {s: sum(1 for x in slots if x["src"] == s) for s in ("auto", "lido")})

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        draw_overlays(img, slots, out_dir)


COL = [(120, 150, 150), (0, 120, 200), (0, 0, 255), (255, 80, 0), (0, 255, 255), (230, 230, 230), (0, 220, 0), (255, 0, 255)]
NAME = ["5", "7.5", "10", "15", "20", "25", "30", "vazio"]


def draw_overlays(img, slots, out_dir, per=8, scale=0.5):
    for ci in sorted({s["col"] for s in slots}):
        col = [s for s in slots if s["col"] == ci]
        for start in range(0, len(col), per):
            part = col[start:start + per]
            vis = img.copy()
            for s in part:
                x0, y0, x1, y1 = int(s["cx"] - s["w"] / 2), int(s["cy"] - s["h"] / 2), int(s["cx"] + s["w"] / 2), int(s["cy"] + s["h"] / 2)
                c = COL[s["cls"]] if s["cls"] >= 0 else (255, 0, 255)
                cv2.rectangle(vis, (x0, y0), (x1, y1), c, 3)
                cv2.putText(vis, f"{s['row']}", (x0 - 70, int(s["cy"]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
                tag = NAME[s["cls"]] + ("" if s["src"] == "lido" else "?")
                cv2.putText(vis, tag, (x1 + 8, int(s["cy"]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
            ys = [s["cy"] for s in part]
            xs = [s["cx"] for s in part]
            y0, y1 = int(min(ys) - 120), int(max(ys) + 120)
            x0, x1 = int(min(xs) - 330), int(max(xs) + 400)
            crop = vis[max(y0, 0):y1, max(x0, 0):x1]
            imwrite(os.path.join(out_dir, f"col{ci}_{start:02d}.jpg"), cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    # 3º argumento = pasta de overlays ("-" para não gerar); 4º = yaml com as classes lidas à mão
    ov = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
    main(sys.argv[1], sys.argv[2], ov, sys.argv[4] if len(sys.argv) > 4 else None)
