"""Gerador de caixas de fusíveis sintéticas, com rótulos YOLO automáticos.

Ideia: em vez de fotografar e desenhar caixas à mão, DESCREVEMOS a caixa (layout YAML),
sorteamos quais fusíveis estão em cada slot, desenhamos a caixa "de frente" (plano canônico)
e depois a "fotografamos" virtualmente: perspectiva, zoom, tamanho de imagem, luz, desfoque,
ruído, JPEG. Como nós colocamos cada fusível, sabemos exatamente onde ele está => rótulo grátis.

Uso (da pasta do projeto):
    python src/fusecheck/synth_box.py --out data/synth_v0 --n 300 --seed 0 --split train \
        --debug-sheet caminho/amostras.jpg

Requer os recortes em data/crops/<classe>/*.png (ver extract_crops.py).
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

from imgio import imread, imwrite
from laudo import load_template

ROOT = Path(__file__).resolve().parents[2]
CLASSES = [l.strip() for l in (ROOT / "configs" / "classes.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
EMPTY = CLASSES.index("empty_slot")
FUSE_IDS = [i for i, c in enumerate(CLASSES) if c != "empty_slot"]

# frequência aproximada de cada fusível numa caixa (valores de partida; ajustaremos com a caixa real)
PRIOR = {"fuse_5A": 14, "fuse_7_5A": 12, "fuse_10A": 14, "fuse_15A": 6, "fuse_20A": 4, "fuse_25A": 12, "fuse_30A": 3}
# pares que o modelo mais confunde: os erros "realistas" do gerador usam estes primeiro
CONFUSABLE = {"fuse_5A": "fuse_25A", "fuse_25A": "fuse_5A", "fuse_7_5A": "fuse_10A", "fuse_10A": "fuse_7_5A"}

OUT_SIZES = [(960, 1280), (1280, 960), (720, 1280), (1080, 1080), (640, 640), (1440, 1920), (1920, 1440)]  # (W, H)
BOX_COLORS = [(255, 0, 255), (0, 165, 255), (0, 0, 255), (255, 100, 0), (0, 255, 255), (255, 255, 255), (0, 255, 0), (128, 128, 0)]


# ----------------------------------------------------------------------------- recortes
def load_crops():
    crops = {}
    for i, name in enumerate(CLASSES):
        files = sorted(glob.glob(str(ROOT / "data" / "crops" / name / "*.png")))
        arr = [imread(f, cv2.IMREAD_UNCHANGED) for f in files]
        arr = [a for a in arr if a is not None and a.ndim == 3 and a.shape[2] == 4]
        if arr:
            crops[i] = arr
    missing = [CLASSES[i] for i in FUSE_IDS if i not in crops]
    if missing:
        raise SystemExit(f"Faltam recortes para: {missing}. Rode extract_crops.py antes.")
    return crops


# ----------------------------------------------------------------------------- layout / configuração
def load_layouts(patterns):
    files = []
    for p in patterns:
        files += glob.glob(p)
    return [yaml.safe_load(open(f, encoding="utf-8")) for f in sorted(files)]


def random_layout(rng):
    """Caixa de formato sorteado, para o modelo não decorar a disposição de um veículo."""
    n, rows = int(rng.integers(1, 8)), int(rng.integers(6, 25))
    w = int(rng.integers(84, 111))
    h = int(w / rng.uniform(2.3, 2.8))
    return {"name": "aleatorio", "seed": int(rng.integers(1 << 30)), "columns": rng.integers(rows // 2, rows + 1, n).tolist(),
            "slot_w": w, "slot_h": h, "pitch_x": int(w * rng.uniform(1.2, 1.6)), "pitch_y": int(h * rng.uniform(1.15, 1.45)),
            "stagger": float(rng.uniform(0, 0.3)), "empty_prob": rng.beta(0.5, 3, n).tolist()}


def vehicle_layout(path):
    """(layout, padrão) a partir do arquivo de um veículo feito no editor de quadro."""
    cols = load_template(path)
    layout = {"name": Path(path).stem, "columns": [len(c) for c in cols], "slot_w": 96, "slot_h": 36,
              "pitch_x": 135, "pitch_y": 45, "stagger": 0.1,
              "empty_prob": [c.count("empty_slot") / len(c) for c in cols]}
    return layout, {(c, r): CLASSES.index(k) for c, col in enumerate(cols) for r, k in enumerate(col)}


def slot_ids(layout):
    return [(c, r) for c, n in enumerate(layout["columns"]) for r in range(n)]


def random_fuse(rng):
    names = list(PRIOR)
    p = np.array([PRIOR[n] for n in names], float)
    return CLASSES.index(names[rng.choice(len(names), p=p / p.sum())])


def make_golden(layout):
    """Padrão correto do veículo: fixo, determinado pela 'seed' do layout."""
    rng = np.random.default_rng(layout["seed"])
    ep = layout["empty_prob"]
    return {s: (EMPTY if rng.random() < ep[s[0]] else random_fuse(rng)) for s in slot_ids(layout)}


def make_scenario(layout, golden, rng):
    """Devolve (configuração atual, modo, slots com erro)."""
    mode = rng.choice(["golden_ok", "golden_errors", "random"], p=[0.2, 0.5, 0.3])
    if mode == "golden_ok":
        return dict(golden), mode, []
    if mode == "random":
        ep = layout["empty_prob"]
        return {s: (EMPTY if rng.random() < ep[s[0]] else random_fuse(rng)) for s in slot_ids(layout)}, mode, []
    cur, errs = dict(golden), []
    slots = slot_ids(layout)
    for k in rng.choice(len(slots), size=int(rng.integers(1, 5)), replace=False):
        s = slots[k]
        old = cur[s]
        r = rng.random()
        if old == EMPTY:
            cur[s] = random_fuse(rng)
        elif r < 0.55:
            conf = CONFUSABLE.get(CLASSES[old])
            cur[s] = CLASSES.index(conf) if conf and rng.random() < 0.6 else random_fuse(rng)
        elif r < 0.80:
            cur[s] = EMPTY
        else:
            cur[s] = random_fuse(rng)
        if cur[s] != old:
            errs.append(f"c{s[0]}r{s[1]}")
    return cur, mode, errs


# ----------------------------------------------------------------------------- desenho do plano canônico
def alpha_paste(dst, rgba, x, y):
    h, w = rgba.shape[:2]
    H, W = dst.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    s = rgba[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    a = s[..., 3:4] / 255.0
    dst[y0:y1, x0:x1] = s[..., :3] * a + dst[y0:y1, x0:x1] * (1 - a)


def prep_fuse(crop, target_w, rng):
    """Redimensiona e perturba levemente um recorte (escala, rotação, brilho)."""
    # proporção fixa (a face do fusível real tem sempre ~2,6:1); isso também corrige a perspectiva
    # leve das fotos de estúdio. Pequena variação de escala por fusível.
    tw = max(int(target_w * rng.uniform(0.95, 1.05)), 8)
    c = cv2.resize(crop, (tw, max(int(tw / 2.6 * rng.uniform(0.95, 1.05)), 4)), interpolation=cv2.INTER_AREA)
    ang = rng.uniform(-3, 3)
    pad = 6
    c = cv2.copyMakeBorder(c, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    M = cv2.getRotationMatrix2D((c.shape[1] / 2, c.shape[0] / 2), ang, 1.0)
    c = cv2.warpAffine(c, M, (c.shape[1], c.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    rgb = c[..., :3].astype(np.float32) * rng.uniform(0.85, 1.1) * (1 + rng.uniform(-0.03, 0.03, 3)).astype(np.float32)
    c[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    ys, xs = np.where(c[..., 3] > 40)
    return c, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def render_plane(layout, config, crops, rng):
    cols = layout["columns"]
    sw, sh, px, py = layout["slot_w"], layout["slot_h"], layout["pitch_x"], layout["pitch_y"]
    m = 70
    Wp, Hp = m * 2 + px * len(cols), m * 2 + py * max(cols) + 170
    low = cv2.resize(rng.normal(0, 6, (6, 4)).astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.normal(0, 7, (Hp, Wp)).astype(np.float32), (0, 0), 1.2)
    plane = (rng.uniform(22, 40) + low + fine)[..., None].repeat(3, 2).astype(np.float32)

    stagger = [rng.uniform(-1, 1) * layout.get("stagger", 0) * py for _ in cols]
    objs, sprites = [], []
    for (c, r), cls in config.items():
        x = int(m + c * px + (px - sw) / 2)
        y = int(m + r * py + (py - sh) / 2 + stagger[c])
        cv2.rectangle(plane, (x - 4, y - 4), (x + sw + 4, y + sh + 4), (58, 58, 58), -1)   # aro do slot
        cv2.rectangle(plane, (x, y), (x + sw, y + sh), (9, 9, 9), -1)                       # cavidade
        slot = (x, y, x + sw, y + sh)
        if cls == EMPTY:
            for cx in (x + 6, x + sw - 12):  # contatos metálicos visíveis num slot vazio
                cv2.rectangle(plane, (cx, y + sh // 2 - 2), (cx + 6, y + sh // 2 + 3), (95, 95, 100), -1)
            objs.append({"cls": cls, "box": slot, "slot": f"c{c}r{r}", "slot_box": slot})
        else:
            sprite, (bx0, bby0, bx1, bby1) = prep_fuse(crops[cls][rng.integers(len(crops[cls]))], sw * 0.92, rng)
            ox = x + (sw - (bx1 - bx0)) // 2 - bx0 + int(rng.integers(-2, 3))
            oy = y + (sh - (bby1 - bby0)) // 2 - bby0 + int(rng.integers(-2, 3))
            sprites.append((sprite, ox, oy))
            objs.append({"cls": cls, "box": (ox + bx0, oy + bby0, ox + bx1, oy + bby1), "slot": f"c{c}r{r}", "slot_box": slot})

    # divisórias entre colunas e um relé como distrator (a caixa real tem relés pretos)
    for c in range(len(cols) + 1):
        xx = m + c * px
        cv2.line(plane, (xx, m - 20), (xx, Hp - 150), (62, 62, 62), 3)
    ry = m + py * max(cols) + 25
    cv2.rectangle(plane, (m + 10, ry), (m + int(px * 1.7), ry + 105), (16, 16, 16), -1)
    cv2.rectangle(plane, (m + 10, ry), (m + int(px * 1.7), ry + 105), (70, 70, 70), 2)
    txt = np.zeros((Hp, Wp), np.uint8)  # putText só aceita 8 bits; desenhamos numa camada auxiliar
    cv2.putText(txt, "24V", (m + 30, ry + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
    plane[txt > 0] = 80

    shadow = np.zeros((Hp, Wp), np.float32)
    for sprite, ox, oy in sprites:
        a = sprite[..., 3].astype(np.float32) / 255.0
        y0, x0 = max(oy + 4, 0), max(ox + 3, 0)
        y1, x1 = min(oy + 4 + a.shape[0], Hp), min(ox + 3 + a.shape[1], Wp)
        if y1 > y0 and x1 > x0:
            shadow[y0:y1, x0:x1] = np.maximum(shadow[y0:y1, x0:x1], a[:y1 - y0, :x1 - x0])
    plane *= (1 - 0.55 * cv2.GaussianBlur(shadow, (0, 0), 3))[..., None]
    for sprite, ox, oy in sprites:
        alpha_paste(plane, sprite, ox, oy)
    return plane, objs


# ----------------------------------------------------------------------------- "fotografar" o plano
def make_background(W, H, rng):
    kind = rng.integers(4)
    base = [(115, 150, 185), (130, 130, 130), (205, 205, 205), (60, 70, 75)][kind]  # papelão, cinza, branco, bancada escura (BGR)
    bg = np.empty((H, W, 3), np.float32)
    bg[:] = np.array(base, np.float32) * rng.uniform(0.8, 1.15)
    bg += cv2.GaussianBlur(rng.normal(0, 10, (H, W)).astype(np.float32), (0, 0), 2.5)[..., None]
    if rng.random() < 0.5:  # haste/cabo escuro vertical, como nas fotos reais
        x = int(rng.uniform(0.7, 0.97) * W)
        cv2.line(bg, (x, 0), (x + int(rng.integers(-40, 40)), H), (22, 22, 22), int(rng.integers(8, 20)))
    return bg


def random_homography(Wp, Hp, Wo, Ho, rng):
    fit = min(Wo / Wp, Ho / Hp)
    s = fit * rng.uniform(0.55, 1.5)
    th = math.radians(rng.choice([0, 90, -90], p=[0.92, 0.04, 0.04]) + rng.uniform(-14, 14))
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    centre = np.array([Wo / 2 + rng.uniform(-0.15, 0.15) * Wo, Ho / 2 + rng.uniform(-0.15, 0.15) * Ho])
    src = np.array([[0, 0], [Wp, 0], [Wp, Hp], [0, Hp]], np.float32)
    jit = rng.uniform(-0.05, 0.05, (4, 2)) * min(Wo, Ho)
    dst = (centre + s * (src - [Wp / 2, Hp / 2]) @ R.T + jit).astype(np.float32)
    return cv2.getPerspectiveTransform(src, dst), s


def photometric(img, rng):
    img = img.astype(np.float32)
    H, W = img.shape[:2]
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = (xx / W - 0.5) * math.cos(ang) + (yy / H - 0.5) * math.sin(ang)
    img *= (1 + rng.uniform(0, 0.35) * g)[..., None] * rng.uniform(0.6, 1.3)
    t = rng.uniform(-0.06, 0.06)           # temperatura de cor: bem pequena, porque a COR identifica a classe
    img[..., 2] *= 1 + t
    img[..., 0] *= 1 - t
    if rng.random() < 0.3:                 # reflexo
        cx, cy, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.08, 0.25) * max(W, H)
        img += 90 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2)))[..., None]
    if rng.random() < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.8))
    img += rng.standard_normal(img.shape, dtype=np.float32) * rng.uniform(0, 6)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(55, 95))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def clip_box(pts, W, H):
    x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    full = max((x1 - x0) * (y1 - y0), 1e-6)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    vis = max(cx1 - cx0, 0) * max(cy1 - cy0, 0) / full
    return (cx0, cy0, cx1, cy1), vis


def generate_one(layout, golden, crops, rng):
    config, mode, errs = make_scenario(layout, golden, rng)
    plane, objs = render_plane(layout, config, crops, rng)
    Hp, Wp = plane.shape[:2]
    Wo, Ho = OUT_SIZES[rng.integers(len(OUT_SIZES))]
    Hm, s = random_homography(Wp, Hp, Wo, Ho, rng)
    if s < 0.8:  # evita serrilhado ao reduzir
        plane = cv2.GaussianBlur(plane, (0, 0), 0.45 / s)
    warped = cv2.warpPerspective(plane, Hm, (Wo, Ho), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones((Hp, Wp), np.float32), Hm, (Wo, Ho), flags=cv2.INTER_LINEAR)[..., None]
    bg = make_background(Wo, Ho, rng)
    img = photometric(warped * mask + bg * (1 - mask), rng)

    labels, quads = [], {}
    for o in objs:
        x0, y0, x1, y1 = o["box"]
        pts = cv2.perspectiveTransform(np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], np.float32), Hm)[0]
        (cx0, cy0, cx1, cy1), vis = clip_box(pts, Wo, Ho)
        sx0, sy0, sx1, sy1 = o["slot_box"]
        quads[o["slot"]] = cv2.perspectiveTransform(np.array([[[sx0, sy0], [sx1, sy0], [sx1, sy1], [sx0, sy1]]], np.float32), Hm)[0].round(1).tolist()
        if vis < 0.6 or (cx1 - cx0) < 8 or (cy1 - cy0) < 8:
            continue
        labels.append((o["cls"], (cx0 + cx1) / 2 / Wo, (cy0 + cy1) / 2 / Ho, (cx1 - cx0) / Wo, (cy1 - cy0) / Ho, o["slot"]))
    info = {"layout": layout["name"], "mode": mode, "errors": errs, "size": [Wo, Ho], "scale": round(s, 2),
            "config": {f"c{c}r{r}": CLASSES[k] for (c, r), k in config.items()},
            "golden": {f"c{c}r{r}": CLASSES[k] for (c, r), k in golden.items()}, "slot_quads": quads}
    return img, labels, info


def draw_debug(img, labels):
    out = img.copy()
    H, W = out.shape[:2]
    for cls, xc, yc, w, h, _ in labels:
        p0 = (int((xc - w / 2) * W), int((yc - h / 2) * H))
        p1 = (int((xc + w / 2) * W), int((yc + h / 2) * H))
        cv2.rectangle(out, p0, p1, BOX_COLORS[cls], max(2, W // 400))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train")
    ap.add_argument("--layouts", nargs="+", default=[str(ROOT / "configs" / "layouts" / "*.yaml")])
    ap.add_argument("--debug-sheet", default=None, help="salva uma folha de contato com caixas desenhadas")
    ap.add_argument("--random", type=float, default=0.0, help="fração das imagens com formato de caixa sorteado")
    ap.add_argument("--veiculo", default=None, help="desenha só o quadro deste arquivo (configs/golden/*.yaml)")
    a = ap.parse_args()

    crops = load_crops()
    if a.veiculo:
        layout, golden = vehicle_layout(a.veiculo)
        layouts, goldens = [layout], {layout["name"]: golden}
    else:
        layouts = load_layouts(a.layouts)
        goldens = {l["name"]: make_golden(l) for l in layouts}
    out = Path(a.out)
    (out / "images" / a.split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / a.split).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    manifest, sheet = [], []
    for i in range(a.n):
        lay = layouts[rng.integers(len(layouts))]
        golden = goldens[lay["name"]]
        if a.random and rng.random() < a.random:
            lay = random_layout(rng)
            golden = make_golden(lay)
        img, labels, info = generate_one(lay, golden, crops, rng)
        stem = f"{a.split}_{a.seed}_{i:05d}"
        imwrite(out / "images" / a.split / f"{stem}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "labels" / a.split / f"{stem}.txt").write_text(
            "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h, _ in labels), encoding="utf-8")
        info["image"] = f"{stem}.jpg"
        info["n_labels"] = len(labels)
        manifest.append(info)
        if a.debug_sheet and len(sheet) < 12:
            d = draw_debug(img, labels)
            sc = min(420 / d.shape[1], 520 / d.shape[0])
            d = cv2.resize(d, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            cell = np.full((520, 420, 3), 40, np.uint8)
            cell[:d.shape[0], :d.shape[1]] = d
            cv2.putText(cell, f"{info['layout']} {info['mode']} {info['size'][0]}x{info['size'][1]}", (4, 512),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            sheet.append(cell)
    with open(out / f"manifest_{a.split}.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(m, ensure_ascii=False) for m in manifest))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n" +
        "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), encoding="utf-8")
    if sheet:
        while len(sheet) % 4:
            sheet.append(np.zeros_like(sheet[0]))
        imwrite(a.debug_sheet, np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet), 4)]))
    counts = np.bincount([int(l.split()[0]) for lf in (out / "labels" / a.split).glob("*.txt")
                          for l in lf.read_text().splitlines() if l.strip()], minlength=len(CLASSES))
    print(f"{a.n} imagens em {out}")
    print("caixas por classe:", dict(zip(CLASSES, counts.tolist())))


if __name__ == "__main__":
    main()
