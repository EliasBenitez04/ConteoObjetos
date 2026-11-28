"""ConteoObjetos V0.2.0 — laboratorio de vision local (Tkinter)."""
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import psutil
import torch
from PIL import Image, ImageTk
from ultralytics import YOLO
import laboratorio as lab

ROOT = lab.ROOT
SETTINGS = ROOT / "config.local.json"
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

try:
    import pynvml
    pynvml.nvmlInit()
except Exception:
    pynvml = None


def load_settings():
    try:
        data = json.loads(SETTINGS.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def put_latest(q, value):
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    q.put_nowait(value)


def safe_error(exc):
    return re.sub(r"rtsp[s]?://[^\s]+", "[URL RTSP oculta]", str(exc), flags=re.I)


def model_classes(model, spec):
    if not spec.strip():
        return None
    names = model.names
    if isinstance(names, list):
        names = dict(enumerate(names))
    lookup = {str(v).casefold(): int(k) for k, v in names.items()}
    chosen = []
    for item in spec.split(","):
        item = item.strip().casefold()
        if item.isdecimal() and int(item) in names:
            chosen.append(int(item))
        elif item in lookup:
            chosen.append(lookup[item])
        else:
            raise ValueError("Clase desconocida: " + item)
    return list(set(chosen))


class App:
    def __init__(self, root):
        self.root = root
        root.title("ConteoObjetos | Laboratorio YOLO26 v0.2.0")
        root.geometry("1280x850")
        root.minsize(900, 650)
        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Metric.TLabel", font=("Segoe UI", 11, "bold"))
        settings = load_settings()
        self.vars = {}
        defaults = dict(kind="RTSP", host="", port="554", stream="stream1",
                        username="", password="", source="0", model="yolo26n.pt",
                        device="auto", conf="0.35", imgsz="640", classes="",
                        tracking=False, auto=False, interval="3", split="train",
                        dataset_classes="botella,caja", epochs="50", batch="8")
        saved = {"kind", "host", "port", "stream", "username", "model", "device", "conf", "imgsz", "classes", "tracking"}
        for name, value in defaults.items():
            v = tk.BooleanVar if isinstance(value, bool) else tk.StringVar
            self.vars[name] = v(value=settings.get(name, value) if name in saved else value)
        self.saved = saved
        self.stop_event = threading.Event()
        self.thread = None
        self.frames = queue.Queue(maxsize=1)
        self.live_changes = queue.Queue(maxsize=1)
        self.events = queue.Queue()
        self.raw = self.annotated = None
        self.image_ref = None
        self.last_capture = 0
        self.last_frame_id = None
        self.last_saved_id = None
        self.proc = None
        self.job_active = False
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.status = tk.StringVar(value="Listo")
        self.metrics = tk.StringVar(value="FPS procesados: —  |  Inferencia: —")
        self.hardware = tk.StringVar(value="Consultando hardware...")
        self.counts = tk.StringVar(value="Sin detecciones")
        self.dataset_status = tk.StringVar()
        self.model_history = tk.StringVar()
        self.log = None
        self.build()
        self.refresh_dataset()
        self.refresh_models()
        self.update_hardware()
        root.after(60, self.tick)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def val(self, name):
        return self.vars[name].get()

    def field(self, parent, row, label, name, options=None, secret=False):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=5, pady=3)
        if options:
            widget = ttk.Combobox(parent, textvariable=self.vars[name], values=options, state="readonly", width=22)
        else:
            widget = ttk.Entry(parent, textvariable=self.vars[name], show="*" if secret else "", width=25)
        widget.grid(row=row, column=1, sticky="ew", padx=5, pady=3)
        parent.columnconfigure(1, weight=1)
        return widget

    def build(self):
        header = ttk.Frame(self.root, padding=12)
        header.pack(fill="x")
        ttk.Label(header, text="ConteoObjetos  /  YOLO26", style="Title.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.status, style="Metric.TLabel").pack(side="right")
        ttk.Label(self.root, textvariable=self.hardware, padding=(12, 2)).pack(fill="x")
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=8)
        live, data, train = [ttk.Frame(self.tabs, padding=10) for _ in range(3)]
        for tab, label in [(live, "Camara y deteccion"), (data, "Dataset y etiquetado"), (train, "Entrenamiento y evaluacion")]:
            self.tabs.add(tab, text=label)
        side = ttk.Frame(live)
        side.pack(side="left", fill="y", padx=(0, 10))
        canvas = tk.Canvas(side, width=345, highlightthickness=0)
        scrollbar = ttk.Scrollbar(side, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="y", expand=True)
        left = ttk.Frame(canvas)
        panel = canvas.create_window((0, 0), window=left, anchor="nw")
        left.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(panel, width=e.width))
        camera = ttk.LabelFrame(left, text="Fuente de video", padding=5)
        camera.pack(fill="x")
        self.field(camera, 0, "Tipo", "kind", ["RTSP", "Archivo / Webcam"])
        self.field(camera, 1, "IP / Host", "host")
        self.field(camera, 2, "Puerto", "port")
        self.field(camera, 3, "Flujo Tapo", "stream", ["stream1", "stream2"])
        self.field(camera, 4, "Usuario", "username")
        self.field(camera, 5, "Contrasena", "password", secret=True)
        self.field(camera, 6, "Archivo / indice", "source")
        ttk.Button(camera, text="Buscar imagen / video", command=self.choose_source).grid(row=7, columnspan=2, sticky="ew", pady=3)
        ttk.Button(camera, text="Guardar configuracion (sin clave)", command=self.save_settings).grid(row=8, columnspan=2, sticky="ew", pady=3)
        detect = ttk.LabelFrame(left, text="Inferencia y ajustes", padding=5)
        detect.pack(fill="x", pady=6)
        self.field(detect, 0, "Modelo", "model")
        ttk.Button(detect, text="Elegir pesos .pt", command=self.choose_model).grid(row=1, columnspan=2, sticky="ew")
        self.field(detect, 2, "Dispositivo", "device", ["auto", "cpu", "0"])
        self.field(detect, 3, "Confianza", "conf")
        self.field(detect, 4, "Resolucion", "imgsz")
        self.field(detect, 5, "Clases (coma)", "classes")
        ttk.Label(detect, text="Vacio = todas; ej. person,cell phone").grid(row=6, columnspan=2, sticky="w")
        ttk.Checkbutton(detect, text="Tracking ByteTrack", variable=self.vars["tracking"]).grid(row=7, columnspan=2, sticky="w")
        actions = ttk.Frame(detect)
        actions.grid(row=8, columnspan=2, sticky="ew", pady=5)
        ttk.Button(detect, text="Aplicar confianza / resolucion / clases", command=self.apply_live).grid(row=9, columnspan=2, sticky="ew")
        ttk.Button(actions, text="Iniciar", command=self.start).pack(side="left", expand=True, fill="x")
        ttk.Button(actions, text="Detener", command=self.stop).pack(side="left", expand=True, fill="x")
        capture = ttk.LabelFrame(left, text="Capturas originales (sin cajas)", padding=5)
        capture.pack(fill="x")
        self.field(capture, 0, "Destino", "split", ["train", "val"])
        self.field(capture, 1, "Cada N segundos", "interval")
        ttk.Checkbutton(capture, text="Captura automatica", variable=self.vars["auto"], command=self.toggle_auto).grid(row=2, columnspan=2, sticky="w")
        ttk.Button(capture, text="Capturar imagen", command=self.capture).grid(row=3, columnspan=2, sticky="ew")
        right = ttk.Frame(live)
        right.pack(side="left", fill="both", expand=True)
        self.video = tk.Label(right, text="Inicia una fuente para ver el video", bg="#18212b", fg="white")
        self.video.pack(fill="both", expand=True)
        ttk.Label(right, textvariable=self.metrics, style="Metric.TLabel").pack(fill="x", pady=5)
        ttk.Label(right, textvariable=self.counts, wraplength=750, justify="left").pack(fill="x")
        ds = ttk.LabelFrame(data, text="Dataset YOLO local", padding=12)
        ds.pack(fill="x")
        self.field(ds, 0, "Clases separadas por coma", "dataset_classes")
        ttk.Button(ds, text="Crear dataset", command=self.create_dataset).grid(row=1, columnspan=2, sticky="ew", pady=5)
        ttk.Label(ds, textvariable=self.dataset_status, justify="left").grid(row=2, columnspan=2, sticky="w")
        for row, (label, cb) in enumerate([
            ("Abrir carpeta dataset", lambda: self.open_folder(lab.DATA)),
            ("Etiquetar entrenamiento", lambda: self.launch_job(["etiquetar", "--split", "train"])),
            ("Etiquetar validacion", lambda: self.launch_job(["etiquetar", "--split", "val"])),
            ("Actualizar cantidades", self.refresh_dataset)], 3):
            ttk.Button(ds, text=label, command=cb).grid(row=row, columnspan=2, sticky="ew", pady=3)
        ttk.Label(data, text="Captura desde la pestana Camara o copia imagenes a images/train y images/val.\n"
                  "Se abre el etiquetador OpenCV: arrastra para dibujar cajas; A/D cambia clase; U deshace;\n"
                  "X limpia; S guarda y avanza; N salta; Q sale. Guarda cajas vacias solo para negativos reales.\n"
                  "Separa sesiones de captura entre train y val; evita fotogramas casi identicos en ambos.",
                  justify="left", padding=12).pack(anchor="w")
        tr = ttk.LabelFrame(train, text="Parametros de entrenamiento", padding=10)
        tr.pack(fill="x")
        self.field(tr, 0, "Modelo base / pesos", "model")
        ttk.Button(tr, text="Elegir modelo", command=self.choose_model).grid(row=1, columnspan=2, sticky="ew")
        self.field(tr, 2, "Dispositivo", "device", ["auto", "cpu", "0"])
        self.field(tr, 3, "Epocas", "epochs")
        self.field(tr, 4, "Batch", "batch")
        self.field(tr, 5, "Resolucion", "imgsz")
        buttons = ttk.Frame(tr)
        buttons.grid(row=6, columnspan=2, sticky="ew", pady=5)
        for label, cb in [("Entrenar", self.train), ("Validar modelo", self.validate), ("Detener tarea", self.stop_job)]:
            ttk.Button(buttons, text=label, command=cb).pack(side="left", fill="x", expand=True)
        history = ttk.LabelFrame(train, text="Historial de modelos locales", padding=8)
        history.pack(fill="x", pady=5)
        self.history_box = ttk.Combobox(history, textvariable=self.model_history, state="readonly")
        self.history_box.pack(side="left", fill="x", expand=True)
        ttk.Button(history, text="Usar modelo", command=self.select_history).pack(side="left")
        ttk.Button(history, text="Actualizar", command=self.refresh_models).pack(side="left")
        ttk.Button(history, text="Abrir resultados", command=lambda: self.open_folder(ROOT/"runs")).pack(side="left")
        ttk.Label(train, text="Consola: progreso, metricas mAP y resultados. Valida cada modelo sobre el mismo conjunto para comparar.").pack(anchor="w")
        console = ttk.Frame(train)
        console.pack(fill="both", expand=True)
        self.log = tk.Text(console, bg="#18212b", fg="#d9e2ec", height=10, wrap="word", state="disabled")
        sb = ttk.Scrollbar(console, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def choose_source(self):
        path = filedialog.askopenfilename(filetypes=[("Imagenes y videos", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mkv *.mov"), ("Todos", "*.*")])
        if path:
            self.vars["kind"].set("Archivo / Webcam")
            self.vars["source"].set(path)

    def choose_model(self):
        path = filedialog.askopenfilename(filetypes=[("Pesos YOLO", "*.pt")])
        if path:
            self.vars["model"].set(path)

    def save_settings(self):
        try:
            data = {k: self.val(k) for k in self.saved}
            if not re.fullmatch(r"[\w.-]*", data["host"]):
                raise ValueError("El host debe ser una IP o nombre, sin URL ni credenciales.")
            SETTINGS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            self.status.set("Configuracion local guardada; clave no guardada")
        except Exception as exc:
            messagebox.showerror("Configuracion", safe_error(exc))

    def get_source(self):
        if self.val("kind") == "RTSP":
            host = self.val("host").strip()
            port = int(self.val("port"))
            if not re.fullmatch(r"[\w.-]+", host) or not 1 <= port <= 65535:
                raise ValueError("IP/host o puerto invalido.")
            if not self.val("username") or not self.val("password"):
                raise ValueError("Ingresa usuario y contrasena de la cuenta de camara.")
            return "rtsp://{}:{}@{}:{}/{}".format(quote(self.val("username"), safe=""),
                   quote(self.val("password"), safe=""), host, port, self.val("stream"))
        source = self.val("source").strip()
        if source.isdecimal():
            return int(source)
        if not Path(source).is_file():
            raise ValueError("Selecciona un archivo existente o un indice de webcam.")
        return source

    def get_device(self):
        value = self.val("device")
        if value == "0" and not torch.cuda.is_available():
            raise ValueError("CUDA no esta disponible. Selecciona CPU o auto.")
        return lab.device(None if value == "auto" else value)

    def start(self):
        if self.job_active or (self.thread and self.thread.is_alive()):
            messagebox.showinfo("Ocupado", "Detene la tarea o deteccion anterior primero.")
            return
        try:
            source = self.get_source()
            conf, size = float(self.val("conf")), int(self.val("imgsz"))
            if not 0 < conf <= 1 or not 32 <= size <= 1536:
                raise ValueError("Confianza 0-1 y resolucion 32-1536.")
            args = (source, self.val("model"), self.get_device(), conf, size,
                    self.val("classes"), self.val("tracking"))
        except Exception as exc:
            messagebox.showerror("Deteccion", safe_error(exc))
            return
        self.raw = self.annotated = None
        self.last_frame_id = self.last_saved_id = None
        while not self.live_changes.empty():
            self.live_changes.get_nowait()
        self.stop_event.clear()
        self.status.set("Conectando / cargando modelo...")
        self.thread = threading.Thread(target=self.detect_worker, args=args, daemon=True)
        self.thread.start()

    def apply_live(self):
        try:
            conf, size = float(self.val("conf")), int(self.val("imgsz"))
            if not 0 < conf <= 1 or not 32 <= size <= 1536:
                raise ValueError("Confianza 0-1 y resolucion 32-1536.")
            if self.thread and self.thread.is_alive():
                put_latest(self.live_changes, (conf, size, self.val("classes")))
            else:
                self.status.set("Ajustes listos para la proxima deteccion")
        except ValueError as exc:
            messagebox.showerror("Ajustes", str(exc))

    def stop(self):
        self.vars["auto"].set(False)
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.status.set("Deteniendo...")

    def detect_worker(self, source, weights, device, conf, size, spec, tracking):
        cap = None
        try:
            model = YOLO(weights)
            classes = model_classes(model, spec)
            still = isinstance(source, str) and Path(source).suffix.lower() in lab.EXTENSIONS and not source.startswith("rtsp://")
            if still:
                frame = cv2.imread(source)
                if frame is None:
                    raise RuntimeError("No se pudo leer la imagen.")
            else:
                if isinstance(source, str) and source.startswith("rtsp://"):
                    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
                else:
                    cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    raise RuntimeError("No se pudo abrir la fuente. Verifica red, cuenta de camara o archivo.")
            self.events.put(("status", "Fuente abierta / iniciando inferencia"))
            previous = time.monotonic()
            fps = 0.0
            seq = 0
            while not self.stop_event.is_set():
                try:
                    new_conf, new_size, new_spec = self.live_changes.get_nowait()
                    try:
                        new_classes = model_classes(model, new_spec)
                        conf, size, classes = new_conf, new_size, new_classes
                        self.events.put(("status", "Ajustes de inferencia aplicados"))
                    except ValueError as exc:
                        self.events.put(("error", str(exc)))
                except queue.Empty:
                    pass
                if not still:
                    ok, frame = cap.read()
                    if not ok:
                        break
                params = dict(conf=conf, imgsz=size, device=device, classes=classes, verbose=False)
                if tracking:
                    result = model.track(frame, persist=True, tracker="bytetrack.yaml", **params)[0]
                else:
                    result = model.predict(frame, **params)[0]
                counts = Counter(result.names[int(c)] for c in result.boxes.cls.cpu().tolist()) if result.boxes is not None else Counter()
                now = time.monotonic()
                instant = 1 / max(now-previous, .001)
                fps = instant if not fps else .85*fps + .15*instant
                previous = now
                seq += 1
                put_latest(self.frames, (frame, result.plot(line_width=2), counts, fps,
                                         result.speed.get("inference", 0), seq))
                if still:
                    break
            self.events.put(("status", "Detenido" if self.stop_event.is_set() else "Fuente finalizada / sin mas fotogramas"))
        except Exception as exc:
            self.events.put(("status", "Error de deteccion"))
            self.events.put(("error", safe_error(exc)))
        finally:
            if cap is not None:
                cap.release()
            self.events.put(("detection_done", None))

    def capture(self, automatic=False):
        if self.raw is None:
            if not automatic:
                messagebox.showinfo("Captura", "Primero obten una imagen de la fuente.")
            return
        if self.last_frame_id == self.last_saved_id:
            return
        if not lab.CONFIG.exists() or self.job_active:
            self.vars["auto"].set(False)
            if not automatic:
                messagebox.showinfo("Captura", "Crea el dataset y termina las tareas activas antes de capturar.")
            return
        target = lab.DATA / "images" / self.val("split")
        target.mkdir(parents=True, exist_ok=True)
        path = target / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8] + ".jpg")
        try:
            if not cv2.imwrite(str(path), self.raw):
                raise OSError("No se pudo guardar la imagen.")
            self.last_saved_id = self.last_frame_id
            self.last_capture = time.monotonic()
            self.status.set("Capturada: " + path.name)
            self.refresh_dataset()
        except Exception as exc:
            self.vars["auto"].set(False)
            messagebox.showerror("Captura", safe_error(exc))

    def toggle_auto(self):
        if self.val("auto"):
            try:
                if not lab.CONFIG.exists() or self.job_active or float(self.val("interval")) < 1:
                    raise ValueError("Crea el dataset, termina tareas y usa un intervalo de al menos 1 segundo.")
            except Exception as exc:
                self.vars["auto"].set(False)
                messagebox.showerror("Captura automatica", safe_error(exc))

    def create_dataset(self):
        if self.job_active:
            return
        classes = [c.strip() for c in self.val("dataset_classes").split(",") if c.strip()]
        if not classes:
            messagebox.showerror("Dataset", "Ingresa al menos una clase.")
            return
        try:
            lab.dataset(SimpleNamespace(clases=classes))
            self.refresh_dataset()
        except (Exception, SystemExit) as exc:
            messagebox.showerror("Dataset", safe_error(exc))

    def refresh_dataset(self):
        lines = []
        for split in ("train", "val"):
            folder = lab.DATA/"images"/split
            images = [p for p in folder.glob("*") if p.suffix.lower() in lab.EXTENSIONS]
            labeled = sum((lab.DATA/"labels"/split/(p.stem+".txt")).exists() for p in images)
            lines.append(f"{split}: {len(images)} imagenes | {labeled} etiquetadas | {len(images)-labeled} pendientes")
        self.dataset_status.set(("Dataset existente" if lab.CONFIG.exists() else "Dataset sin crear")+"\n"+"\n".join(lines))

    def refresh_models(self):
        paths = sorted((ROOT/"runs").glob("**/weights/*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        values = ["yolo26n.pt", "yolo26s.pt", "yolo26m.pt"] + [str(p) for p in paths]
        self.history_box.configure(values=values)
        if self.model_history.get() not in values:
            self.model_history.set(values[0])

    def select_history(self):
        self.vars["model"].set(self.model_history.get())

    def open_folder(self, path):
        path.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(path))
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def train(self):
        try:
            epochs, batch, size = (int(self.val(k)) for k in ("epochs","batch","imgsz"))
            if min(epochs,batch,size) < 1:
                raise ValueError("Parametros positivos requeridos.")
            args = ["entrenar", "--model", self.val("model"), "--epochs", str(epochs),
                    "--batch", str(batch), "--imgsz", str(size), "--device", str(self.get_device())]
            self.launch_job(args)
        except Exception as exc:
            messagebox.showerror("Entrenamiento", safe_error(exc))

    def validate(self):
        try:
            self.launch_job(["validar", "--model", self.val("model"), "--device", str(self.get_device()),
                             "--imgsz", str(int(self.val("imgsz")))])
        except Exception as exc:
            messagebox.showerror("Validacion", safe_error(exc))

    def launch_job(self, args):
        if self.job_active or (self.thread and self.thread.is_alive()):
            messagebox.showinfo("Ocupado", "Detene deteccion o tarea antes de iniciar otra.")
            return
        if not lab.CONFIG.exists():
            messagebox.showerror("Dataset", "Crea el dataset primero.")
            return
        self.vars["auto"].set(False)
        command = [sys.executable, "-u", str(ROOT/"laboratorio.py")] + args
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            self.proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                         env=env, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        except OSError as exc:
            messagebox.showerror("Tarea", safe_error(exc))
            return
        self.job_active = True
        self.append_log("\n>>> " + " ".join(args) + "\n")
        self.status.set("Tarea activa: "+args[0])
        if args[0] != "etiquetar":
            self.tabs.select(2)
        proc = self.proc
        def read():
            try:
                for line in proc.stdout:
                    self.events.put(("log", line))
            finally:
                proc.stdout.close()
                self.events.put(("job_done", proc.wait()))
        threading.Thread(target=read, daemon=True).start()

    def stop_job(self):
        if self.proc and self.proc.poll() is None:
            if messagebox.askyesno("Detener", "Interrumpir la tarea? Puede perderse el progreso no guardado."):
                self.proc.terminate()

    def append_log(self, value):
        self.log.configure(state="normal")
        self.log.insert("end", value)
        if int(self.log.index("end-1c").split(".")[0]) > 3000:
            self.log.delete("1.0", "500.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def update_hardware(self):
        try:
            cpu = psutil.cpu_percent()
            mem = psutil.virtual_memory()
            label = f"CPU total {cpu:.0f}% | RAM {mem.used/2**30:.1f}/{mem.total/2**30:.1f} GB"
            if pynvml:
                for i in range(pynvml.nvmlDeviceGetCount()):
                    h = pynvml.nvmlDeviceGetHandleByIndex(i)
                    gpu = pynvml.nvmlDeviceGetUtilizationRates(h)
                    vram = pynvml.nvmlDeviceGetMemoryInfo(h)
                    temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                    label += f" | GPU {i}: {gpu.gpu}% / {temp} C / VRAM {vram.used/2**30:.1f}/{vram.total/2**30:.1f} GB"
            else:
                label += " | CUDA disponible" if torch.cuda.is_available() else " | CPU / sin CUDA"
            self.hardware.set(label)
        except Exception:
            self.hardware.set("Metricas de hardware parcialmente no disponibles")
        self.root.after(1200, self.update_hardware)

    def tick(self):
        for _ in range(120):
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self.status.set(value)
            elif kind == "error":
                messagebox.showerror("Deteccion", value)
            elif kind == "log":
                self.append_log(value)
            elif kind == "detection_done":
                self.vars["auto"].set(False)
            elif kind == "job_done":
                self.job_active = False
                self.proc = None
                self.status.set(f"Tarea finalizada (codigo {value})")
                self.append_log(f"\nCodigo de salida: {value}\n")
                self.refresh_dataset()
                self.refresh_models()
        try:
            self.raw, self.annotated, counts, fps, ms, seq = self.frames.get_nowait()
            self.last_frame_id = seq
            self.metrics.set(f"FPS procesados: {fps:.1f} | Inferencia: {ms:.1f} ms | Total actual: {sum(counts.values())}")
            self.counts.set("   |   ".join(f"{k}: {v}" for k,v in counts.items()) or "Sin detecciones")
            self.draw()
            if self.val("auto"):
                try:
                    interval = float(self.val("interval"))
                    if interval < 1:
                        raise ValueError()
                    if time.monotonic()-self.last_capture >= interval:
                        self.capture(automatic=True)
                except ValueError:
                    self.vars["auto"].set(False)
        except queue.Empty:
            pass
        self.root.after(60, self.tick)

    def draw(self):
        h,w = self.annotated.shape[:2]
        vw,vh = self.video.winfo_width(), self.video.winfo_height()
        scale = min(max(vw, 200)/w, max(vh, 150)/h, 1.0)
        resized = cv2.resize(self.annotated, (max(1,int(w*scale)),max(1,int(h*scale))))
        self.image_ref = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        self.video.configure(image=self.image_ref, text="")

    def close(self):
        if self.job_active and not messagebox.askyesno("Salir", "Hay una tarea activa. Interrumpir y salir?"):
            return
        self.stop_event.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
