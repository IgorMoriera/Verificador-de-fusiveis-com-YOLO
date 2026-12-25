"""Propaga a grade de slots da foto-padrão (golden) para as outras fotos e gera rótulos YOLO.

Como: pontos de interesse SIFT na região dos fusíveis da foto-padrão são casados com cada foto;
o RANSAC acha a homografia (a "mudança de ponto de vista" da caixa) e levamos os 69 slots junto.

Conferência independente: a foto é "desentortada" para o ponto de vista do padrão e comparamos a COR de cada
slot com a do padrão (espaço Lab, depois de descontar a diferença de exposição). Slot com cor muito
diferente é marcado para revisão: ou o alinhamento falhou ali, ou o fusível é realmente outro.

Uso:
    python propagate_labels.py <golden.jpg> <golden.json> <pasta_fotos> <pasta_saida> [<folha.jpg>]

Saída: <saida>/images/all/*.jpg, <saida>/labels/all/*.txt, <saida>/review/*.jpg, <saida>/report.json
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np

from imgio import imread, imwrite

S = 0.5          # SIFT roda em meia resolução
DE_FLAG = 28.0   # diferença de cor (Lab) acima da qual o slot vai para revisão
CLASSES = ["fuse_5A", "fuse_7_5A", "fuse_10A", "fuse_15A", "fuse_20A", "fuse_25A", "fuse_30A", "empty_slot"]
COL = [(120, 150, 150), (0, 120, 200), (0, 0, 255), (255, 80, 0), (0, 255, 255), (230, 230, 230), (0, 220, 0), (200, 200, 0)]
L_WEIGHT = 0.35  # a luz muda de foto para foto; o brilho (L) pesa menos que o matiz (a, b) na conferência
NAME = ["5A", "7.5A", "10A", "15A", "20A", "25A", "30A", "vazio"]


def slot_quad(s):
    x0, y0, x1, y1 = s["cx"] - s["w"] / 2, s["cy"] - s["h"] / 2, s["cx"] + s["w"] / 2, s["cy"] + s["h"] / 2
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def gray_small(img):
    return cv2.cvtColor(cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def estimate_homography(sift, kp_g, des_g, target):
    kp_t, des_t = sift.detectAndCompute(gray_small(target), None)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_g, des_t, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return None, 0, len(good)
    src = np.float32([kp_g[m.queryIdx].pt for m in good])
    dst = np.float32([kp_t[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        return None, 0, len(good)
    Hf = np.diag([1 / S, 1 / S, 1]) @ H @ np.diag([S, S, 1])   # de meia resolução para resolução cheia
    return Hf, int(inl.sum()), len(good)


def lab_means(img_lab, slots, shrink=(0.5, 0.45)):
    out = []
    for s in slots:
        w, h = s["w"] * shrink[0], s["h"] * shrink[1]
        x0, x1, y0, y1 = int(s["cx"] - w / 2), int(s["cx"] + w / 2), int(s["cy"] - h / 2), int(s["cy"] + h / 2)
        patch = img_lab[max(y0, 0):y1, max(x0, 0):x1].reshape(-1, 3)
        out.append(np.median(patch, axis=0) if len(patch) else np.zeros(3))
    return np.array(out, np.float32)


def main(golden_path, golden_json, photos_dir, out_dir, sheet=None):
    golden = imread(golden_path)
    slots = json.load(open(golden_json, encoding="utf-8"))["slots"]
    Hg, Wg = golden.shape[:2]
    for sub in ("images/all", "labels/all", "review"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    # pontos SIFT do padrão só na região dos slots (o que importa) + margem
    roi = np.zeros((int(Hg * S), int(Wg * S)), np.uint8)
    xs = [q for s in slots for q in slot_quad(s)[:, 0]]
    ys = [q for s in slots for q in slot_quad(s)[:, 1]]
    x0, x1, y0, y1 = (int(v * S) for v in (min(xs) - 150, max(xs) + 150, min(ys) - 150, max(ys) + 150))
    roi[max(y0, 0):y1, max(x0, 0):x1] = 255
    sift = cv2.SIFT_create(nfeatures=8000)
    kp_g, des_g = sift.detectAndCompute(gray_small(golden), roi)
    print(f"padrão: {len(kp_g)} pontos")
    glab = cv2.cvtColor(golden, cv2.COLOR_BGR2LAB).astype(np.float32)
    g_mean = lab_means(glab, slots)

    report, thumbs = {}, []
    for f in sorted(os.listdir(photos_dir)):
        if not f.lower().endswith(".jpg"):
            continue
        img = imread(os.path.join(photos_dir, f))
        Himg, Wimg = img.shape[:2]
        if os.path.abspath(os.path.join(photos_dir, f)) == os.path.abspath(golden_path):
            H, inl, nm = np.eye(3), 9999, 9999
        else:
            H, inl, nm = estimate_homography(sift, kp_g, des_g, img)
        if H is None or inl < 25:
            print(f"{f}: FALHOU (inliers={inl}, bons={nm})")
            report[f] = {"ok": False, "inliers": inl}
            continue

        # conferência de cor no ponto de vista do padrão
        warped = cv2.warpPerspective(img, np.linalg.inv(H), (Wg, Hg))
        wlab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        t_mean = lab_means(wlab, slots)
        diff = t_mean - g_mean
        diff -= np.median(diff, axis=0)                       # desconta diferença global de exposição
        diff[:, 0] *= L_WEIGHT
        de = np.linalg.norm(diff, axis=1)

        labels, flagged, vis = [], [], img.copy()
        for s, d in zip(slots, de):
            q = cv2.perspectiveTransform(slot_quad(s)[None], H.astype(np.float32))[0]
            bx0, by0, bx1, by1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
            area = max((bx1 - bx0) * (by1 - by0), 1e-6)
            cx0, cy0, cx1, cy1 = max(bx0, 0), max(by0, 0), min(bx1, Wimg), min(by1, Himg)
            visible = max(cx1 - cx0, 0) * max(cy1 - cy0, 0) / area
            if visible < 0.5:
                continue
            bad = bool(d > DE_FLAG)
            if bad:
                flagged.append({"slot": s["id"], "esperado": NAME[s["cls"]], "dE": round(float(d), 1)})
            if not bad:  # slot sinalizado (oclusão/alinhamento duvidoso) NÃO entra no rótulo de treino; fica no relatório
                labels.append(f"{s['cls']} {(cx0 + cx1) / 2 / Wimg:.6f} {(cy0 + cy1) / 2 / Himg:.6f} {(cx1 - cx0) / Wimg:.6f} {(cy1 - cy0) / Himg:.6f}")
            c = (255, 0, 255) if bad else COL[s["cls"]]
            cv2.rectangle(vis, (int(cx0), int(cy0)), (int(cx1), int(cy1)), c, 6 if bad else 3)
            cv2.putText(vis, NAME[s["cls"]] + ("?" if bad else ""), (int(cx0) + 6, int(cy0) + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                        (0, 255, 0) if not bad else (255, 0, 255), 4)
        stem = os.path.splitext(f)[0]
        shutil.copy(os.path.join(photos_dir, f), os.path.join(out_dir, "images", "all", f))
        open(os.path.join(out_dir, "labels", "all", stem + ".txt"), "w", encoding="utf-8").write("\n".join(labels))
        small = cv2.resize(vis, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)
        imwrite(os.path.join(out_dir, "review", stem + ".jpg"), small)
        thumbs.append(cv2.resize(small, (300, 400)))
        report[f] = {"ok": True, "inliers": inl, "boxes": len(labels), "sinalizados": flagged,
                     "dE_mediano": round(float(np.median(de)), 1), "dE_p90": round(float(np.percentile(de, 90)), 1)}
        print(f"{f}: inliers={inl:4d}  caixas={len(labels):2d}  sinalizados={len(flagged):2d}  dE mediano={np.median(de):.1f} p90={np.percentile(de, 90):.1f}")

    json.dump(report, open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if sheet and thumbs:
        while len(thumbs) % 4:
            thumbs.append(np.zeros_like(thumbs[0]))
        imwrite(sheet, np.vstack([np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
