# ConteoObjetos — laboratorio YOLO26

Versión 0.1.0. Laboratorio local de detección, tracking, etiquetado y entrenamiento de objetos y personas. Independiente de CONTEOPERSONAS.

## Instalar en Windows
Requisitos: Git y Python 3.12 de 64 bits. En PowerShell:

```powershell
git clone https://github.com/EliasBenitez04/ConteoObjetos.git
cd ConteoObjetos
cmd /c instalar.bat
```

El instalador permite elegir CPU o NVIDIA CUDA 12.8 (requiere controlador compatible). Internet necesario para instalar y descargar pesos. Ejecutar después:

```powershell
.\.venv\Scripts\python.exe laboratorio.py info
.\.venv\Scripts\python.exe laboratorio.py detectar --source 0
.\.venv\Scripts\python.exe laboratorio.py detectar --source 0 --personas
.\.venv\Scripts\python.exe laboratorio.py detectar --source "C:\Videos\prueba.mp4" --tracking
```

También acepta una imagen. ESC/Q cierra la visualización. --device cpu fuerza CPU, --device 0 usa GPU. El conteo es por fotograma, no acumulado ni entradas/salidas. Los IDs de tracking son temporales, no identidades.

## Enseñar objetos propios
```powershell
.\.venv\Scripts\python.exe laboratorio.py dataset --clases botella caja
```

Copiar imágenes a dataset/images/train y dataset/images/val (80/20 orientativo, sin imágenes casi idénticas entre conjuntos). Etiquetar todas las instancias:
```powershell
.\.venv\Scripts\python.exe laboratorio.py etiquetar --split train
.\.venv\Scripts\python.exe laboratorio.py etiquetar --split val
```

Arrastrar el ratón para dibujar cajas; A/D cambia clase; U deshace; X limpia; S guarda y avanza; N salta sin guardar; Q sale. Guardar sin cajas solo para negativos reales.
```powershell
.\.venv\Scripts\python.exe laboratorio.py entrenar --epochs 50 --batch 8
.\.venv\Scripts\python.exe laboratorio.py validar --model runs/laboratorio/entrenamiento/weights/best.pt
.\.venv\Scripts\python.exe laboratorio.py detectar --source 0 --model runs/laboratorio/entrenamiento/weights/best.pt
```

Si ya existe entrenamiento, Ultralytics puede incrementar el nombre de carpeta. Consultar ruta en consola. El modelo base no aprende automáticamente durante la detección. Un nuevo modelo aprende las clases del dataset y no conserva necesariamente las demás clases COCO. Usar datos propios con autorización; no subir imágenes, pesos ni videos al repositorio público. Consultar licencia AGPL/Enterprise de Ultralytics antes de uso comercial.

Documentación: https://docs.ultralytics.com/es/models/yolo26/
