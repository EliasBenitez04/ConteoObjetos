# ConteoObjetos — laboratorio YOLO26

Versión 0.2.0. Laboratorio local de detección, tracking, etiquetado y entrenamiento de objetos y personas. Independiente de CONTEOPERSONAS.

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

## Interfaz grafica V0.2.0

Si ya instalaste las dependencias, no reinstales PyTorch ni pip. Desde la raiz:

```powershell
git pull origin master
.\.venv\Scripts\python.exe interfaz.py
```

O ejecuta abrir.bat. Tkinter viene con la instalacion normal de Python para Windows. Pillow, psutil y NVML se utilizan desde las dependencias de Ultralytics; para metricas NVIDIA, si no esta presente, instalar nvidia-ml-py. La temperatura y VRAM dependen del controlador.

- Camara: elegir RTSP, IP, puerto, stream1/stream2, usuario y clave de cuenta de camara Tapo. Guardar configuracion conserva los parametros no secretos en config.local.json (ignorado por Git); la clave se ingresa al abrir. No pegar URL completa en el campo host.
- Deteccion: modelo, CPU/CUDA, umbral, resolucion y clases COCO o personalizadas (nombres originales o IDs separados por coma); dejar clases vacio para todas. Confianza, resolucion y filtro de clases se pueden aplicar en vivo con el boton correspondiente; cambiar fuente, pesos, dispositivo o tracking requiere detener e iniciar nuevamente. Webcam mediante indice 0; tambien imagenes o videos locales. Los FPS mostrados son procesados, no FPS garantizados de la camara.
- Dataset: crear clases en su pestana antes de capturar. Capturas manuales o automaticas guardan el fotograma ORIGINAL sin cajas. Elegir train o val; separar sesiones de captura, no fotogramas casi identicos.
- Etiquetar: detener deteccion y abrir editor de train o val; controles indicados en la pestana. Se usa el editor OpenCV existente en ventana separada.
- Entrenar: detener deteccion; ajustar parametros; consola muestra avance. Validacion muestra mAP50 y mAP50-95; comparar manualmente modelos con el mismo dataset. Historial lista pesos locales y permite seleccionarlos para una nueva deteccion.
- Limites: un dataset activo, una fuente/tarea a la vez; sin reconexion automatica ni conteo acumulado. El aprendizaje requiere etiquetas y entrenamiento explicitos. La interfaz no guarda contrasenas; OpenCV puede emitir diagnosticos RTSP en la consola, no compartirlos sin ocultar credenciales.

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
