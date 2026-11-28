"""Laboratorio local YOLO26. Ejecutar desde la raíz del proyecto."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
CONFIG = DATA / "data.yaml"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def device(value):
    return value if value is not None else (0 if torch.cuda.is_available() else "cpu")


def info(_):
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.cuda.is_available())
    print("Dispositivo:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")


def detectar(a):
    model = YOLO(a.model)
    classes = None
    if a.personas:
        classes = [int(k) for k, v in model.names.items() if v.lower() in ("person", "persona")]
        if not classes:
            raise SystemExit("El modelo no tiene una clase person/persona.")
    source = int(a.source) if a.source.isdecimal() else a.source
    kwargs = dict(source=source, stream=True, conf=a.conf, imgsz=a.imgsz,
                  device=device(a.device), classes=classes, verbose=False)
    stream = model.track(**kwargs, tracker="bytetrack.yaml", persist=True) if a.tracking else model.predict(**kwargs)
    try:
        for result in stream:
            frame = result.plot()
            counts = Counter(int(v) for v in result.boxes.cls.cpu().tolist()) if result.boxes is not None else {}
            cv2.putText(frame, f"Total: {sum(counts.values())}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2)
            for i, (cls, count) in enumerate(sorted(counts.items()), 1):
                cv2.putText(frame, f"{result.names[cls]}: {count}", (12, 28 + i * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
            cv2.imshow("YOLO26 - deteccion", frame)
            still = isinstance(source, str) and Path(source).suffix.lower() in EXTENSIONS
            if cv2.waitKey(0 if still else 1) & 255 in (27, ord("q")):
                break
    finally:
        stream.close()
        cv2.destroyAllWindows()


def dataset(a):
    if len(set(a.clases)) != len(a.clases):
        raise SystemExit("Las clases deben ser unicas.")
    if CONFIG.exists():
        old = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        if old.get("names") != a.clases:
            raise SystemExit("Ya existe un dataset con otras clases. Respaldarlo antes de cambiar sus clases.")
    for split in ("train", "val"):
        for folder in ("images", "labels"):
            (DATA / folder / split).mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(yaml.safe_dump(dict(path=str(DATA), train="images/train",
                                         val="images/val", names=a.clases),
                                    allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("Dataset:", CONFIG)


def config():
    if not CONFIG.exists():
        raise SystemExit("Primero ejecutar dataset --clases nombre1 nombre2")
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["path"] = str(DATA)
    CONFIG.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cfg


def etiquetar(a):
    names = config()["names"]
    images = sorted(p for p in (DATA / "images" / a.split).iterdir() if p.suffix.lower() in EXTENSIONS)
    if not images:
        raise SystemExit("No hay imagenes en ese conjunto.")
    window = "Etiquetador YOLO26"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cls = 0
    try:
        for index, path in enumerate(images):
            im = cv2.imread(str(path))
            if im is None:
                print("No se pudo leer:", path)
                continue
            h, w = im.shape[:2]
            scale = min(1.0, 1050 / w, 650 / h)
            view = cv2.resize(im, (max(1, round(w * scale)), max(1, round(h * scale))))
            vh, vw = view.shape[:2]
            label = DATA / "labels" / a.split / (path.stem + ".txt")
            boxes = []
            if label.exists():
                for line in label.read_text(encoding="utf-8").splitlines():
                    c, x, y, bw, bh = map(float, line.split())
                    boxes.append((int(c), round((x-bw/2)*vw), round((y-bh/2)*vh),
                                  round((x+bw/2)*vw), round((y+bh/2)*vh)))
            start = None
            end = None

            def mouse(event, x, y, flags, param):
                nonlocal start, end
                x, y = max(0, min(vw-1, x)), max(0, min(vh-1, y))
                if event == cv2.EVENT_LBUTTONDOWN:
                    start = end = (x, y)
                elif event == cv2.EVENT_MOUSEMOVE and start is not None:
                    end = (x, y)
                elif event == cv2.EVENT_LBUTTONUP and start is not None:
                    x1, x2 = sorted((start[0], x))
                    y1, y2 = sorted((start[1], y))
                    if x2-x1 >= 3 and y2-y1 >= 3:
                        boxes.append((cls, x1, y1, x2, y2))
                    start = end = None

            cv2.setMouseCallback(window, mouse)
            while True:
                frame = view.copy()
                for c, x1, y1, x2, y2 in boxes:
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(frame, names[c], (x1,max(15,y1-4)), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,0), 2)
                if start is not None and end is not None:
                    cv2.rectangle(frame, start, end, (0,255,255), 2)
                cv2.putText(frame, f"{index+1}/{len(images)} | Clase: {names[cls]} | Cajas: {len(boxes)}",
                            (5,20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,255), 2)
                cv2.imshow(window, frame)
                key = cv2.waitKey(30) & 255
                if key == ord("a"):
                    cls = (cls-1) % len(names)
                elif key == ord("d"):
                    cls = (cls+1) % len(names)
                elif key == ord("u") and boxes:
                    boxes.pop()
                elif key == ord("x"):
                    boxes.clear()
                elif key == ord("s"):
                    lines = [f"{c} {(x1+x2)/(2*vw):.6f} {(y1+y2)/(2*vh):.6f} {(x2-x1)/vw:.6f} {(y2-y1)/vh:.6f}"
                             for c,x1,y1,x2,y2 in boxes]
                    label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                    print("Guardado:", label.name)
                    break
                elif key == ord("n"):
                    break
                elif key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return
    finally:
        cv2.destroyAllWindows()


def entrenar(a):
    config()
    for split in ("train", "val"):
        images = [p for p in (DATA/"images"/split).iterdir() if p.suffix.lower() in EXTENSIONS]
        if not images:
            raise SystemExit(f"No hay imagenes en {split}.")
        if len({p.stem for p in images}) != len(images):
            raise SystemExit(f"Nombres de imagen duplicados en {split}.")
        missing = [p.name for p in images if not (DATA/"labels"/split/(p.stem+".txt")).exists()]
        if missing:
            raise SystemExit(f"Faltan etiquetas en {split}: {', '.join(missing[:10])}")
    model = YOLO(a.model)
    model.train(data=str(CONFIG), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                device=device(a.device), workers=0, project=str(ROOT/"runs"/"laboratorio"),
                name="entrenamiento")
    print("Resultados:", model.trainer.save_dir)


def validar(a):
    config()
    result = YOLO(a.model).val(data=str(CONFIG), device=device(a.device), imgsz=a.imgsz, workers=0)
    print("mAP50:", result.box.map50, "| mAP50-95:", result.box.map)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info").set_defaults(func=info)
    p = sub.add_parser("dataset")
    p.add_argument("--clases", nargs="+", required=True)
    p.set_defaults(func=dataset)
    p = sub.add_parser("etiquetar")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.set_defaults(func=etiquetar)
    p = sub.add_parser("detectar")
    p.add_argument("--source", default="0")
    p.add_argument("--conf", type=float, default=.35)
    p.add_argument("--personas", action="store_true")
    p.add_argument("--tracking", action="store_true")
    p.set_defaults(func=detectar)
    t = sub.add_parser("entrenar")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch", type=int, default=8)
    t.set_defaults(func=entrenar)
    v = sub.add_parser("validar")
    v.set_defaults(func=validar)
    for cmd in (p, t, v):
        cmd.add_argument("--model", default="yolo26n.pt", required=cmd is v)
        cmd.add_argument("--device", default=None)
        cmd.add_argument("--imgsz", type=int, default=640)
    a = parser.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
