"""Teste do bot sem Telegram e sem modelo: python test_bot.py"""
import os
import re
from types import SimpleNamespace

import cv2
import numpy as np

from bot_telegram import handle, load_detector, vehicles
from laudo import CLASSES, ROOT, load_template

jpg = cv2.imencode(".jpg", np.zeros((1600, 1200, 3), np.uint8))[1].tobytes()
template = load_template(vehicles()["box_a"])


def dets(cols):
    return [(CLASSES.index(n), 200 + 250 * c, 100 + 60 * r, 80, 40) for c, col in enumerate(cols) for r, n in enumerate(col)]


def send(message, found=(), data=jpg, chat=1):
    out = []
    handle({"chat": {"id": chat}, **message}, chosen, {1}, lambda img: list(found),
           lambda c, text, photo=None: out.append((text, photo)), lambda file_id: data)
    return out


chosen = {}
photo = {"photo": [{"file_id": "x"}]}
assert "chat id é 2" in send({"text": "/start"}, chat=2)[0][0]
assert send(photo)[0][0].startswith("Veículos:")                       # foto sem veículo escolhido
assert send({"text": "/veiculo ../../x"})[0][0].startswith("Veículos:") and not chosen
assert "4 colunas, 69 posições, 52 fusíveis" in send({"text": "/veiculo box_a"})[0][0]

(caption, image), (vectors, _) = send(photo, dets(template))
assert "APROVADO: 69/69" in caption and image is not None and "coluna 4 real:" in vectors
wrong = [list(c) for c in template]
wrong[1][3] = "fuse_30A"
caption = send(photo, dets(wrong))[0][0]
assert "REPROVADO: 68/69" in caption and "esperado 5A, achado 30A" in caption

assert "Não consegui montar o laudo" in send(photo)[0][0]              # nada detectado
assert "Não consegui abrir" in send(photo, data=b"lixo")[0][0]

# load_detector entrega classe, caixa e confiança, que o laudo usa
os.environ.setdefault("YOLO_OFFLINE", "true")
import torch
import ultralytics
from ultralytics.engine.results import Boxes


class FakeYOLO:
    names = dict(enumerate(CLASSES))

    def __init__(self, weights):
        pass

    def predict(self, img, **kwargs):
        return [SimpleNamespace(boxes=Boxes(torch.tensor([[10, 10, 50, 30, 0.75, 1]]), (100, 100)))]


ultralytics.YOLO = FakeYOLO
assert load_detector("fake.pt")(None) == [(1, 30.0, 20.0, 40.0, 20.0, 0.75)]

# o editor de quadro precisa usar as mesmas classes do modelo
html = (ROOT / "tools" / "editor_quadro.html").read_text(encoding="utf-8")
assert re.findall(r"(fuse_\w+|empty_slot): \[", html) == CLASSES
print("ok")
