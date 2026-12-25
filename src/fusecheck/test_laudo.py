"""Teste do laudo sem imagens: python test_laudo.py"""
from laudo import CLASSES, compare, verdict

T = [["fuse_5A", "fuse_10A", "empty_slot", "fuse_15A", "fuse_20A"], ["fuse_25A", "fuse_30A", "fuse_5A", "fuse_10A", "fuse_7_5A"]]


def dets(cols):
    """duas colunas inclinadas, passo de 100 px"""
    return [(CLASSES.index(n), 100 + 300 * c + 0.05 * r * 100, 100 + 100 * r, 80, 40)
            for c, col in enumerate(cols) for r, n in enumerate(col)]


def bad(result):
    return [(r["col"], r["row"], r["status"]) for r in result if r["status"] != "ok"]


full = dets(T)
assert verdict(compare(full, T)) == "APROVADO"
assert verdict(compare(list(reversed(full)), T)) == "APROVADO"  # a ordem das detecções não importa

swapped = dets([T[0], ["fuse_25A", "fuse_30A", "fuse_25A", "fuse_10A", "fuse_7_5A"]])
assert bad(compare(swapped, T)) == [(1, 2, "errado")]

for gone in (0, 2, 4):  # falta no topo, no meio e embaixo: só aquela posição é apontada, nada "escorrega"
    missing = [d for i, d in enumerate(full) if i != gone]
    result = compare(missing, T)
    assert bad(result) == [(0, gone, "nao_detectado")], (gone, bad(result))
    assert verdict(result) == "CONFERIR"

def error(d, template=T):
    try:
        compare(d, template)
    except ValueError as e:
        return str(e)


sure = [(*d, 0.9) for d in full]
loose = [(2, 700, 150, 80, 40, 0.3), (2, 950, 600, 80, 40, 0.3)]  # caixas soltas, longe das colunas
assert verdict(compare(sure + loose, T)) == "APROVADO"
extra = (2, 100, 40, 80, 40, 0.3)  # uma a mais em cima da 1ª coluna, pouco confiante
assert verdict(compare(sure + [extra], T)) == "APROVADO"
twice = (CLASSES.index("empty_slot"), 112, 301, 40, 40, 0.95)  # caixa pequena dentro de um slot já visto, mesmo mais confiante que ele
assert bad(compare(sure + [twice], T)) == []
assert bad(compare([d for i, d in enumerate(sure) if i != 3] + [twice], T)) == [(0, 3, "nao_detectado")]
shifted = [d for i, d in enumerate(sure) if i != 2] + [(2, 100, 40, 80, 40, 0.6)]  # falsa em cima e uma faltando
assert bad(compare(shifted, T)) == [(0, 2, "nao_detectado")]
exchanged = dets([["fuse_10A", "fuse_5A", *T[0][2:]], T[1]])  # troca de lugar continua sendo 2 erros
assert bad(compare(exchanged, T)) == [(0, 0, "errado"), (0, 1, "errado")]
long = [T[0] + T[1], T[1] + T[0]]  # 10 posições, com um vão físico no meio
gap = [(d[0], d[1], d[2] + (300 if d[2] > 500 else 0), 80, 40) for d in dets(long)]
assert verdict(compare(gap, long)) == "APROVADO"
assert bad(compare(gap[:1] + gap[2:], long)) == [(0, 1, "nao_detectado")]
assert "8 detecções" in error(sure + [(2, 100 + 0.05 * y, y, 80, 40, 0.3) for y in (600, 700, 800)])
third = [(d[0], d[1] + 600, d[2], 80, 40, 0.9) for d in sure[:5]]
assert "coluna a mais" in error(sure + third)
assert "só 2 de 5" in error(sure[:5] + sure[5:7])
seq = [["fuse_5A", "fuse_10A", "fuse_15A", "fuse_20A", "fuse_25A", "fuse_30A", "fuse_7_5A", "empty_slot"], T[1]]
# 4 errados que, lidos uma posição abaixo, "casariam": as caixas seguras ficam onde estão, sem virar falsa
moved = dets([["fuse_10A", "fuse_15A", "fuse_20A", "fuse_5A", *seq[0][4:]], seq[1]])
assert bad(compare([(*d, 0.95) for d in moved], seq)) == [(0, i, "errado") for i in range(4)]

print("ok")
