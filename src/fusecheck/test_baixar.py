"""Testa a espera e o download com um Kaggle de mentira."""
import tempfile
from pathlib import Path

import baixar_modelo as m


def falso(estados):
    def kaggle(*args):
        if args[0] == "status":
            return f'u/n has status "KernelWorkerStatus.{estados.pop(0)}"'
        Path(args[args.index("-p") + 1], "best.pt").write_bytes(b"pesos")
        return ""

    return kaggle


m.time.sleep = lambda s: None
with tempfile.TemporaryDirectory() as tmp:
    m.DESTINO = Path(tmp) / "models" / "best.pt"
    estados = ["QUEUED", "RUNNING", "COMPLETE"]
    m.kaggle = falso(estados)
    m.main(["u/n"])
    assert m.DESTINO.read_bytes() == b"pesos" and not estados

    m.DESTINO.unlink()
    m.kaggle = falso(["ERROR"])
    try:
        m.main(["u/n"])
        raise AssertionError("devia ter parado no erro")
    except SystemExit as e:
        assert "sucesso" in str(e)
    assert not m.DESTINO.exists()
print("ok")
