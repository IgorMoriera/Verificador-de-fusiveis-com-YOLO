"""Bot do Telegram: o operador escolhe o veículo, manda a foto e recebe o laudo.

Uso (PowerShell, na pasta do projeto):
    $env:TELEGRAM_TOKEN = "<token criado no @BotFather>"
    $env:TELEGRAM_CHAT_IDS = "<quem pode usar, separados por vírgula>"   # sem isso o bot só informa o seu id
    python src/fusecheck/bot_telegram.py models/best.pt

O token é uma senha: fica só na variável de ambiente, nunca no código nem no git.
"""
import os
import sys
import time
import traceback

import cv2
import numpy as np
import requests

from laudo import CLASSES, ROOT, compare, draw, load_template, report


def vehicles():
    return {p.stem.removesuffix("_classes"): p for p in sorted((ROOT / "configs" / "golden").glob("*.yaml"))}


def handle(msg, chosen, allowed, detect, reply, fetch):
    """Trata uma mensagem. `chosen` guarda o veículo de cada conversa."""
    # shortcut: a escolha se perde se o bot reiniciar; gravar em arquivo se isso incomodar
    chat = msg["chat"]["id"]
    if chat not in allowed:
        return reply(chat, f"Acesso não autorizado. Seu chat id é {chat}: peça para incluí-lo em TELEGRAM_CHAT_IDS.")
    cars = vehicles()
    words = msg.get("text", "").split()
    file = msg.get("document") or (msg.get("photo") or [None])[-1]  # o Telegram lista a maior foto por último

    if words[:1] == ["/veiculo"] and words[1:] and words[1] in cars:
        cols = load_template(cars[words[1]])
        chosen[chat] = words[1]
        slots = [n for col in cols for n in col]
        return reply(chat, f"Veículo {words[1]}: {len(cols)} colunas, {len(slots)} posições, "
                           f"{sum(n != 'empty_slot' for n in slots)} fusíveis. Aguardando a foto.")
    menu = "Veículos: " + ", ".join(cars) + "\nEnvie /veiculo <nome> e depois a foto da caixa."
    if not file or chosen.get(chat) not in cars:
        return reply(chat, menu)

    img = cv2.imdecode(np.frombuffer(fetch(file["file_id"]), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return reply(chat, "Não consegui abrir a imagem. Envie como foto (JPEG ou PNG).")
    try:
        result = compare(detect(img), load_template(cars[chosen[chat]]))
    except ValueError as e:
        return reply(chat, f"Não consegui montar o laudo ({e}). Fotografe a caixa inteira, com as colunas na vertical.")
    photo = draw(img, result)
    k = 1600 / max(photo.shape[:2])
    if k < 1:
        photo = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    head, _, vectors = report(result).partition("\ncoluna 1 virtual:")
    reply(chat, f"Veículo {chosen[chat]}\n{head}"[:1024], photo)
    reply(chat, f"coluna 1 virtual:{vectors}"[:4096])


def load_detector(weights):
    from ultralytics import YOLO

    model = YOLO(weights)
    if list(model.names.values()) != CLASSES:
        sys.exit("Este modelo não tem as classes de configs/classes.txt.")

    def detect(img):
        # a confiança vai junto: o laudo usa para escolher entre caixas repetidas ou sobrando
        b = model.predict(img, imgsz=1280, conf=0.25, agnostic_nms=True, verbose=False)[0].boxes
        return [(int(c), *xywh, p) for c, xywh, p in zip(b.cls.tolist(), b.xywh.tolist(), b.conf.tolist())]

    return detect


def main():
    token = os.environ.get("TELEGRAM_TOKEN")
    if not token:
        sys.exit("Defina a variável de ambiente TELEGRAM_TOKEN.")
    allowed = {int(x) for x in os.environ.get("TELEGRAM_CHAT_IDS", "").split(",") if x.strip()}
    detect = load_detector(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "models" / "best.pt"))
    api = f"https://api.telegram.org/bot{token}/"

    def call(method, files=None, **data):
        r = requests.post(api + method, data=data, files=files, timeout=70)
        r.raise_for_status()
        return r.json()["result"]

    def fetch(file_id):
        path = call("getFile", file_id=file_id)["file_path"]
        r = requests.get(f"https://api.telegram.org/file/bot{token}/{path}", timeout=70)
        r.raise_for_status()
        return r.content

    def reply(chat, text, photo=None):
        if photo is None:
            call("sendMessage", chat_id=chat, text=text)
        else:
            jpg = cv2.imencode(".jpg", photo)[1].tobytes()
            call("sendPhoto", files={"photo": ("laudo.jpg", jpg)}, chat_id=chat, caption=text)

    # erros do requests trazem a URL com o token: deles só se imprime o tipo
    try:
        name = call("getMe")["username"]
    except requests.RequestException as e:
        sys.exit(f"Não consegui falar com o Telegram ({type(e).__name__}). Confira o token e a internet.")
    print(f"Bot @{name} no ar. Ctrl+C para parar.")

    chosen, offset = {}, 0
    while True:
        try:
            updates = call("getUpdates", offset=offset, timeout=50)
        except requests.RequestException as e:
            print("Telegram indisponível:", type(e).__name__)
            time.sleep(5)
            continue
        for u in updates:
            offset = u["update_id"] + 1
            if "message" not in u:
                continue
            try:
                handle(u["message"], chosen, allowed, detect, reply, fetch)
            except requests.RequestException as e:
                print("Falha de rede ao responder:", type(e).__name__)
            except Exception:  # uma mensagem ruim não pode derrubar o bot
                traceback.print_exc()


if __name__ == "__main__":
    main()
