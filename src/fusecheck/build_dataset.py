"""Monta o dataset de treino: sintético + fotos reais + trocas digitais.

Uso: python build_dataset.py <pasta_nova> [--synth 3000] [--swaps 30]

Gera <pasta>/data.yaml (etapa 1: tudo) e <pasta>/finetune.yaml (etapa 2: só fotos reais e trocas).
A divisão treino/validação/teste é por FOTO, definida em swap_augment.py.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from laudo import CLASSES, ROOT
from swap_augment import split_of

HERE = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def write_yaml(path, train, val, test):
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    path.write_text(f"path: {path.parent.as_posix()}\ntrain: {train}\nval: {val}\ntest: {test}\nnames:\n{names}", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--synth", type=int, default=3000)
    ap.add_argument("--swaps", type=int, default=30, help="variações por foto real")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True)  # falha se já existir: não misturamos dados de rodadas diferentes
    box = ROOT / "data" / "box_yolo"

    for photo in sorted((box / "images" / "all").glob("*.jpg")):
        for sub, f in (("images", photo), ("labels", box / "labels" / "all" / f"{photo.stem}.txt")):
            dest = out / "real" / sub / split_of(photo.stem)
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dest)
    run("synth_box.py", "--out", out / "synth", "--n", a.synth, "--random", 0.6)
    run("swap_augment.py", box / "images" / "all", box / "labels" / "all", out / "swaps", "--n", a.swaps)

    val = ["swaps/images/swap_val", "real/images/val"]
    test = ["real/images/test"]
    real = ["swaps/images/swap", "real/images/train"]
    write_yaml(out / "data.yaml", ["synth/images/train", *real], val, test)
    write_yaml(out / "finetune.yaml", real, val, test)
    print("dataset pronto em", out)


if __name__ == "__main__":
    main()
