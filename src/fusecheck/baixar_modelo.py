"""Espera o treino salvo no Kaggle terminar e baixa o best.pt para models/.

Uso: python baixar_modelo.py <usuario>/<nome-do-notebook>
Uma vez só, antes: python -m pip install kaggle   e   python -m kaggle auth login
Vale para versões criadas com Save Version -> Save & Run All (a Draft Session não fica salva).
"""
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DESTINO = Path(__file__).resolve().parents[2] / "models" / "best.pt"


def kaggle(*args):
    r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", *args],
                       capture_output=True, encoding="utf-8", errors="replace")
    if r.returncode:
        sys.exit(f"O comando do Kaggle falhou (instalou e fez o login? ver o topo deste arquivo):\n{r.stdout}{r.stderr}")
    return r.stdout


def main(argv):
    if len(argv) != 1:
        sys.exit(__doc__)
    nome = argv[0]
    while True:
        saida = kaggle("status", nome)
        achado = re.search(r'has status "([^"]+)"', saida)
        status = achado.group(1).lower() if achado else ""
        if "complete" in status:
            break
        if not status or "error" in status or "cancel" in status:
            sys.exit(f"O treino não terminou com sucesso:\n{saida}")
        print(time.strftime("%H:%M"), "ainda treinando; olho de novo em 5 minutos (Ctrl+C para parar)", flush=True)
        time.sleep(300)

    with tempfile.TemporaryDirectory() as tmp:
        kaggle("output", nome, "-p", tmp, "--file-pattern", r"^best\.pt$")  # só o modelo escolhido (seção 6)
        baixado = Path(tmp) / "best.pt"
        if not baixado.exists():
            sys.exit("A última versão salva não tem best.pt: confira no Kaggle se o notebook chegou à seção 6.")
        DESTINO.parent.mkdir(exist_ok=True)
        shutil.move(baixado, DESTINO)
    print(f"Modelo salvo em {DESTINO} ({DESTINO.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1:])
