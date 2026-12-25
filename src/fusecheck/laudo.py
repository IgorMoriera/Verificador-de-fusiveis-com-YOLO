"""Laudo: detecções (formato YOLO) -> vetor por posição -> compara com o modelo virtual.

Uso: python laudo.py <foto.jpg> <deteccoes.txt> <modelo.yaml> <saida.jpg>

O modelo virtual é um YAML com uma lista por coluna, de cima para baixo (ver configs/golden/box_a_classes.yaml).
A foto precisa estar em pé (colunas na vertical, inclinação de até ~8 graus).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from imgio import imread, imwrite

ROOT = Path(__file__).resolve().parents[2]
CLASSES = (ROOT / "configs" / "classes.txt").read_text(encoding="utf-8").split()
SHORT = {c: c.replace("fuse_", "").replace("7_5", "7,5").replace("empty_slot", "vazio") for c in CLASSES}


def split_columns(xy, sizes, width):
    """Acha as colunas do molde, testando inclinações; devolve índices de cima para baixo, esquerda -> direita.

    Caixas soltas (marca no rótulo, reflexo) ficam fora dos grupos e são ignoradas.
    """
    best = None
    for slope in np.linspace(-0.15, 0.15, 301):
        x = xy[:, 0] - slope * xy[:, 1]
        order = np.argsort(x)
        # nas fotos reais, colunas vizinhas distam mais de 1,2 largura; dentro da coluna o salto não passa de 0,2
        groups = sorted(np.split(order, np.where(np.diff(x[order]) > 0.6 * width)[0] + 1), key=len, reverse=True)
        cols = sorted(groups[:len(sizes)], key=lambda g: x[g].mean())
        if len(cols) < len(sizes):
            continue
        rest = max((len(g) for g in groups[len(sizes):]), default=0)
        score = (sum(abs(len(g) - n) for g, n in zip(cols, sizes)),
                 sum(((x[g] - x[g].mean()) ** 2).sum() for g in cols))
        if best is None or score < best[0]:
            best = (score, cols, rest)
    if best is None:
        raise ValueError("não achei as colunas: a foto não mostra a caixa")
    if best[2] >= 4:
        raise ValueError("há uma coluna a mais do que no veículo escolhido")
    return [g[np.argsort(xy[g, 1])] for g in best[1]]


def place(ys, conf, found, expected):
    """Alinha as caixas de uma coluna (de cima para baixo) às posições do molde -> {posição: índice da caixa}.

    Programação dinâmica: ganha 1 ponto cada classe igual; perde pelo desacordo entre a distância na foto e a
    distância em posições (no máximo 1: há colunas com vãos físicos) e por caixa descartada (mais de 1 ponto,
    para uma troca de lugar não virar "uma caixa a mais e uma faltando").
    """
    m, n = len(ys), len(expected)
    # shortcut: passo = mediana dos vãos; coluna muito curta com vão físico e falha pode alinhar errado
    pitch = np.median(np.diff(ys)) if m > 1 else 1
    # quanto mais seguro o modelo está de uma caixa, mais classes a favor são precisas para chamá-la de falsa
    # (no modelo treinado: caixas certas com confiança >= 0,78; sobras, ~0,4). Custo de descartar a..b-1: skip[b]-skip[a]
    # shortcut: com dezenas de fusíveis errados ainda pode deslocar um trecho (8 de 192 no teste em massa)
    skip = np.concatenate(([0], np.cumsum(1.1 + 0.25 * conf + 5 * np.maximum(conf - 0.6, 0))))
    best = {}  # (caixa, posição) -> (pontos, anterior)
    for i in range(m):
        for r in range(n):
            options = [(-skip[i], None)]
            for (j, s), (score, _) in best.items():
                if j < i and s < r:
                    off = min(abs((ys[i] - ys[j]) / pitch - (r - s)), 1)
                    options.append((score - off - (skip[i] - skip[j + 1]), (j, s)))
            score, prev = max(options, key=lambda o: o[0])
            best[i, r] = (score + (found[i] == expected[r]), prev)
    end = max(best, key=lambda k: best[k][0] - (skip[m] - skip[k[0] + 1]))
    out = {}
    while end:
        out[end[1]] = end[0]
        end = best[end][1]
    return out


def compare(dets, template):
    """dets: lista de (classe, cx, cy, w, h[, confiança]) em pixels. template: lista de colunas.

    Devolve uma linha por posição.
    """
    if len(dets) < len(template):
        raise ValueError("menos detecções que colunas: a foto não mostra a caixa")
    xy = np.array([[d[1], d[2]] for d in dets], float)
    conf = np.array([d[5] if len(d) > 5 else 1.0 for d in dets])
    height = np.median([d[4] for d in dets])
    sizes = [len(col) for col in template]
    out = []
    for c, (group, expected) in enumerate(zip(split_columns(xy, sizes, np.median([d[3] for d in dets])), template)):
        n = len(expected)
        # o mesmo slot visto duas vezes (uma caixa dentro da outra): fica a mais confiante.
        # Vizinhos reais distam pelo menos 1,2 altura.
        g = [group[0]]
        for i in group[1:]:
            if xy[i, 1] - xy[g[-1], 1] < 0.5 * height:
                g[-1] = max(g[-1], i, key=lambda k: conf[k])
            else:
                g.append(i)
        if len(g) < n / 2:
            raise ValueError(f"coluna {c + 1}: só {len(g)} de {n} posições detectadas")
        if len(g) > n + 2:  # até 2 caixas falsas são descartadas; mais que isso, a foto não bate com o veículo
            raise ValueError(f"coluna {c + 1}: {len(g)} detecções para {n} posições")
        found = [CLASSES[dets[i][0]] for i in g]
        by_row = {r: g[i] for r, i in place(xy[g, 1], conf[g], found, expected).items()}
        rows = sorted(by_row)
        pts = xy[[by_row[r] for r in rows]]
        fx, fy = (np.polyfit(rows, pts[:, k], 1) if len(rows) > 1 else [0, pts[0, k]] for k in (0, 1))
        for r in range(n):
            if r in by_row:
                d = dets[by_row[r]]
                name, box = CLASSES[d[0]], d[1:5]
                status = "ok" if name == expected[r] else "errado"
            else:
                name, box, status = None, (np.polyval(fx, r), np.polyval(fy, r), *dets[g[0]][3:5]), "nao_detectado"
            out.append({"col": c, "row": r, "expected": expected[r], "found": name, "status": status, "box": box})
    return out


def verdict(result):
    s = {r["status"] for r in result}
    return "REPROVADO" if "errado" in s else "CONFERIR" if "nao_detectado" in s else "APROVADO"


def report(result):
    lines = [f"{verdict(result)}: {sum(r['status'] == 'ok' for r in result)}/{len(result)} posições corretas"]
    for r in result:
        if r["status"] != "ok":
            achado = SHORT[r["found"]] if r["found"] else "não detectado"
            lines.append(f"  coluna {r['col'] + 1}, posição {r['row'] + 1}: esperado {SHORT[r['expected']]}, achado {achado}")
    for c in sorted({r["col"] for r in result}):
        col = [r for r in result if r["col"] == c]
        lines.append(f"coluna {c + 1} virtual: " + " ".join(SHORT[r["expected"]] for r in col))
        lines.append(f"coluna {c + 1} real:    " + " ".join(SHORT[r["found"]] if r["found"] else "?" for r in col))
    return "\n".join(lines)


def draw(img, result):
    out = img.copy()
    t = max(img.shape[1] // 500, 2)
    scale = img.shape[1] / 1900
    tags = []  # etiquetas vão por último, para nenhum círculo vizinho passar por cima
    for r in result:
        cx, cy, w, h = (int(v) for v in r["box"])
        color = {"ok": (0, 200, 0), "errado": (0, 0, 255), "nao_detectado": (0, 220, 255)}[r["status"]]
        cv2.ellipse(out, (cx, cy), (int(w * 0.62), int(h * 0.68)), 0, 0, 360, color, t if r["status"] == "ok" else t * 2)
        if r["status"] == "ok":
            s = h // 4
            pts = np.array([[cx + w // 2 - s, cy], [cx + w // 2, cy + s], [cx + w // 2 + 2 * s, cy - s]], np.int32)
            cv2.polylines(out, [pts], False, color, t * 2)
        else:
            text = f"deve {SHORT[r['expected']]}" if r["status"] == "errado" else f"? {SHORT[r['expected']]}"
            tags.append((text, cx + int(w * 0.5), cy, color))
    for text, x, cy, color in tags:
        _tag(out, text, x, cy, color, scale, t)
    head = {"APROVADO": (0, 200, 0), "REPROVADO": (0, 0, 255), "CONFERIR": (0, 220, 255)}[verdict(result)]
    _tag(out, f"{verdict(result)} {sum(r['status'] == 'ok' for r in result)}/{len(result)}", 30, int(90 * scale), head, scale * 1.6, t)
    return out


def _tag(img, text, x, cy, color, scale, t):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    x = min(x, img.shape[1] - tw - 10)
    cv2.rectangle(img, (x - 8, cy - th), (x + tw + 8, cy + th), color, -1)
    cv2.putText(img, text, (x, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t)


def load_dets(path, W, H):
    rows = [l.split() for l in Path(path).read_text().splitlines() if l.strip()]
    return [(int(r[0]), float(r[1]) * W, float(r[2]) * H, float(r[3]) * W, float(r[4]) * H) for r in rows]


def load_template(path):
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cols = [d[k] for k in sorted(d, key=lambda k: int(k[1:]))]
    bad = {n for col in cols for n in col} - set(CLASSES)
    if bad or not all(cols):
        raise ValueError(f"{Path(path).name}: coluna vazia ou fusível desconhecido {bad or ''}")
    return cols


def run(photo, dets_path, template_path, out_path):
    img = imread(photo)
    result = compare(load_dets(dets_path, img.shape[1], img.shape[0]), load_template(template_path))
    small = cv2.resize(draw(img, result), None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
    imwrite(out_path, small)
    Path(out_path).with_suffix(".txt").write_text(report(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(report(run(*sys.argv[1:5])))
