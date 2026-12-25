"""Empacota código + dados em outputs/fusecheck_kaggle.zip, para subir como dataset PRIVADO no Kaggle.

Uso: python pack_kaggle.py
"""
import sys
import zipfile

import cv2

from imgio import imread
from laudo import ROOT


def main():
    photos = sorted(ROOT.glob("data/box_yolo/images/all/*.jpg"))
    crops = sorted(ROOT.glob("data/crops/*/*.png"))
    if not photos or not crops:
        sys.exit("Faltam data/box_yolo (rode propagate_labels.py) ou data/crops (rode extract_crops.py).")
    out = ROOT / "outputs" / "fusecheck_kaggle.zip"
    out.parent.mkdir(exist_ok=True)
    files = [f for p in ("src/fusecheck/*.py", "configs/**/*", "tools/*.html", "data/box_yolo/labels/all/*.txt")
             for f in sorted(ROOT.glob(p)) if f.is_file()]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files + crops:
            z.write(f, f.relative_to(ROOT).as_posix())
        for f in photos:  # 1920 px bastam para treinar em 1280 e deixam o envio bem menor
            img = imread(f)
            k = 1920 / max(img.shape[:2])
            if k < 1:
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            z.writestr(f.relative_to(ROOT).as_posix(), cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB): {len(photos)} fotos, {len(crops)} recortes")


if __name__ == "__main__":
    main()
