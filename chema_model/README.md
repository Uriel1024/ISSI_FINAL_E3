# vision_model

Implementación limpia, autocontenida y documentada en español de **`vision_model`** en **PyTorch puro** para la detección en tiempo real de **5 clases específicas**:

| Índice | Etiqueta (ES) | Etiqueta (EN) |
|---:|---|---|
| `0` | `persona` | `person` |
| `1` | `carro` | `car` |
| `2` | `camión` | `truck` |
| `3` | `autobús` | `bus` |
| `4` | `teléfono celular` | `cell phone` |

## 1. Arquitectura general de `vision_model`

`vision_model` se divide en tres macro-bloques:

1. **`VisionBackbone` (CSPDarknet + SPPF)** — Extrae mapas de características jerárquicos en tres resoluciones:
   - **P3/8** (`64 × 80 × 80`): alto detalle espacial para objetos pequeños.
   - **P4/16** (`128 × 40 × 40`): escala intermedia.
   - **P5/32** (`256 × 20 × 20`): alto contenido semántico tras el bloque **SPPF** (*Spatial Pyramid Pooling - Fast*).
2. **`VisionNeck` (FPN + PAN)** — Combina información semántica profunda con detalles espaciales finos:
   - Rama descendente (**FPN**): sobremuestrea (`Nearest Neighbor ×2`) y fusiona `P5 → P4 → P3`.
   - Rama ascendente (**PAN**): submuestrea (`Conv 3×3, stride=2`) y propaga localización precisa `P3 → P4 → P5`.
3. **Cabeza `Detect` Desacoplada y Libre de Anclas + DFL** — Predice distancias `(left, top, right, bottom)` desde el centro de cada celda (8,400 puntos totales para `640×640`: `80² + 40² + 20² = 8400`):
   - **Rama de cajas (`cv2`)**: usa *Distribution Focal Loss* (DFL) con `reg_max = 16` bins por lado (`4 × 16 = 64` canales).
   - **Rama de clasificación (`cv3`)**: salida recortada a **`nc = 5`** clases (`persona`, `carro`, `camión`, `autobús`, `teléfono celular`).

## 2. Tabla capa por capa (`640×640`, `nc=5`)

Constantes de escala `n`: `depth_multiple = 0.33`, `width_multiple = 0.25`, `max_channels = 1024`.

| Índice | Etapa | Módulo | Entrada → Salida (`640×640`) | Parámetros |
|---:|---|---|---|---:|
| 0 | Backbone | `Conv(3, 16, k=3, s=2)` (`stem`) | `(1, 3, 640, 640) → (1, 16, 320, 320)` | 464 |
| 1 | Backbone | `Conv(16, 32, k=3, s=2)` (`stage2_conv`) | `(1, 16, 320, 320) → (1, 32, 160, 160)` | 4,672 |
| 2 | Backbone | `C2f(32, 32, n=1, shortcut=True)` | `(1, 32, 160, 160) → (1, 32, 160, 160)` | 7,360 |
| 3 | Backbone | `Conv(32, 64, k=3, s=2)` (`stage3_conv`) | `(1, 32, 160, 160) → (1, 64, 80, 80)` | 18,560 |
| 4 | Backbone | `C2f(64, 64, n=2, shortcut=True)` (**P3/8**) | `(1, 64, 80, 80) → (1, 64, 80, 80)` | 49,664 |
| 5 | Backbone | `Conv(64, 128, k=3, s=2)` (`stage4_conv`) | `(1, 64, 80, 80) → (1, 128, 40, 40)` | 73,984 |
| 6 | Backbone | `C2f(128, 128, n=2, shortcut=True)` (**P4/16**) | `(1, 128, 40, 40) → (1, 128, 40, 40)` | 197,632 |
| 7 | Backbone | `Conv(128, 256, k=3, s=2)` (`stage5_conv`) | `(1, 128, 40, 40) → (1, 256, 20, 20)` | 295,424 |
| 8 | Backbone | `C2f(256, 256, n=1, shortcut=True)` | `(1, 256, 20, 20) → (1, 256, 20, 20)` | 460,288 |
| 9 | Backbone | `SPPF(256, 256, k=5)` (**P5/32**) | `(1, 256, 20, 20) → (1, 256, 20, 20)` | 164,608 |
| 10–12 | Neck (FPN) | `Upsample×2 + Concat(P4) + C2f(384, 128, n=1)` | `→ (1, 128, 40, 40)` | 148,224 |
| 13–15 | Neck (FPN) | `Upsample×2 + Concat(P3) + C2f(192, 64, n=1)` (**out P3**) | `→ (1, 64, 80, 80)` | 37,248 |
| 16 | Neck (PAN) | `Conv(64, 64, k=3, s=2)` (`pan_p3_down`) | `(1, 64, 80, 80) → (1, 64, 40, 40)` | 36,992 |
| 17–18 | Neck (PAN) | `Concat + C2f(192, 128, n=1)` (**out P4**) | `→ (1, 128, 40, 40)` | 123,648 |
| 19 | Neck (PAN) | `Conv(128, 128, k=3, s=2)` (`pan_p4_down`) | `(1, 128, 40, 40) → (1, 128, 20, 20)` | 147,712 |
| 20–21 | Neck (PAN) | `Concat(P5) + C2f(384, 256, n=1)` (**out P5**) | `→ (1, 256, 20, 20)` | 493,056 |
| 22 | Head | `Detect(nc=5, ch=(64, 128, 256), reg_max=16)` | `→ (1, 9, 8400)` | 879,439 |
| **Total** | | | **124 módulos hoja (16 params fijos en DFL)** | **3,138,975** |

- Parámetros entrenables: **3,138,959**
- Parámetros fijos (convolución integral de `DFL`): **16**

## 3. Estructura de archivos

- `pyproject.toml`: definición del proyecto (`torch`, `numpy`, `pillow`, `opencv-python`).
- `modules.py`: bloques atómicos (`Conv`, `Bottleneck`, `C2f`, `SPPF`, `DFL`, `make_anchors`, `dist2bbox`, `Detect`).
- `model.py`: ensamblaje de `VisionBackbone`, `VisionNeck`, `VisionModel`, función `vision_model` e inspección de tensores (`inspect_forward`).
- `postprocess.py`: `letterbox`, `preprocess_image`, `nms_pytorch`, `non_max_suppression`, `scale_boxes`, `CLASS_NAMES_ES` y `CLASS_NAMES_EN`.
- `visualize.py`: paleta de colores por clase (`CLASS_PALETTE`) y por persona (`PERSON_PALETTE`), renderizado de cajas (`draw_detections`) y cuadrícula 2×2 de mapas de activación (`save_feature_maps`).
- `tracker.py`: rastreador `PersonTracker` en NumPy puro que asigna identificadores secuenciales persistentes (`persona #1`, `persona #2`, ...) entre cuadros de video.
- `infer.py`: script CLI de inferencia en imágenes y visualización de mapas de características.
- `live_detect.py`: script de detección en vivo en tiempo real para cámara web, videos e imágenes (ventana nativa o servidor `--web`).
- `inspect_dataset.py`: script de inspección del mini-dataset y comparación visual (*Ground Truth* vs predicciones de `vision_model`).
- `vision_model.pth`: pesos preentrenados ajustados exclusivamente a las 5 clases activas.
- `assets/sample.jpg`: imagen de muestra incluida.
- `dataset/`: mini-dataset de 25 imágenes etiquetadas (5 por clase) extraído de Microsoft COCO 2017 (`images/`, `labels/`, `annotations.json`, `classes.txt`, `stats.json`, `preview_ground_truth.png`).

## 4. Instalación y uso

```bash
cd vision_model
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy pillow opencv-python
```

### Detección en vivo (cámara web, videos e imágenes)

```bash
# Cámara web en vivo con recuadros y etiquetas en español
.venv/bin/python live_detect.py --source 0 --fp16

# Modo navegador (ideal en Wayland/Hyprland si falla la ventana OpenCV)
.venv/bin/python live_detect.py --source 0 --web --port 8000 --fp16

# Analizar una imagen y guardarla anotada
.venv/bin/python live_detect.py --source assets/sample.jpg --save outputs/resultado.png --no-show

# Procesar un archivo de video y guardarlo anotado
.venv/bin/python live_detect.py --source mi_video.mp4 --save outputs/video_detectado.mp4 --no-show
```

Controles en ventana: `q` o `ESC` para salir, `s` para guardar una captura en `outputs/`, y `espacio` para pausar/reanudar. Usa `--lang en` si prefieres etiquetas en inglés. Cada nueva persona detectada recibe un identificador secuencial (`persona #1`, `persona #2`, ...) persistente entre cuadros mediante `PersonTracker` y un contorno de color distinto tomado de `PERSON_PALETTE`.

### Inferencia académica y mapas de características

```bash
.venv/bin/python infer.py
```

Utiliza `vision_model.pth` y `assets/sample.jpg` por defecto para generar:
- `outputs/detections.png`: imagen con las cajas y etiquetas detectadas.
- `outputs/feature_maps_p3_p4_p5.png`: cuadrícula 2×2 con la entrada *LetterBox* y las activaciones espaciales medias en `P3/8`, `P4/16` y `P5/32`.

## 5. Base de datos de entrenamiento (Microsoft COCO 2017) y mini-dataset incluido

Los pesos preentrenados incluidos en `vision_model.pth` provienen de un entrenamiento sobre **Microsoft COCO 2017** (*Common Objects in Context*, `https://cocodataset.org`), cuya versión completa ocupa **~20.3 GB** (**118,287** imágenes en `train2017` y **5,000** imágenes en `val2017`). Posteriormente, la capa final de clasificación de la cabeza `Detect` se podó exclusivamente a las **5 clases de interés**, conservando la precisión original de los detectores sin depender del dataset completo ni de las 75 categorías restantes.

### Distribución exacta en COCO 2017 y en el mini-dataset local

El siguiente resumen (almacenado en `dataset/stats.json`) detalla cuántas imágenes y cajas delimitadoras no aglomeradas (`iscrowd = 0`) tiene cada una de las 5 clases en el dataset original de entrenamiento/validación y en el mini-dataset de muestra incluido:

| Índice `vision_model` | Clase (ES / EN) | ID original COCO | `train2017` (imgs / cajas) | `val2017` (imgs / cajas) | Mini-dataset (`dataset/`, cajas) |
|---:|---|---:|---:|---:|---:|
| `0` | `persona` (`person`) | `1` | 64,115 / 257,253 | 2,693 / 10,777 | 29 |
| `1` | `carro` (`car`) | `3` | 12,251 / 43,533 | 535 / 1,918 | 5 |
| `2` | `camión` (`truck`) | `8` | 6,127 / 9,970 | 250 / 414 | 7 |
| `3` | `autobús` (`bus`) | `6` | 3,952 / 6,061 | 189 / 283 | 6 |
| `4` | `teléfono celular` (`cell phone`) | `77` | 4,803 / 6,422 | 214 / 262 | 8 |
| **Total (5 clases)** | | | **118,287 imgs totales** | **5,000 imgs totales** | **25 imgs / 55 cajas** |

### Contenido de `dataset/` y formato de etiquetas

- `dataset/images/`: **25 imágenes reales** seleccionadas de `val2017` (5 representativas por cada clase).
- `dataset/labels/`: **25 archivos `.txt`** (uno por imagen) con una caja por línea en coordenadas normalizadas en `[0, 1]` con formato `class_id cx cy w h` (centro horizontal, centro vertical, ancho y alto relativos al tamaño de la imagen). Ejemplo real de `dataset/labels/000000421455.txt`:
  ```text
  4 0.212360 0.733707 0.242680 0.483147
  0 0.262670 0.605853 0.342900 0.759013
  1 0.459080 0.490280 0.908080 0.968613
  2 0.921150 0.810973 0.067420 0.078960
  ```
- `dataset/annotations.json`: subconjunto estructurado en formato JSON con las 5 categorías (`0..4`), metadatos de las 25 imágenes y las 55 cajas en píxeles `[x, y, width, height]`.
- `dataset/classes.txt`: lista ordenada de las 5 clases (`persona` a `teléfono celular`).
- `dataset/stats.json`: conteos completos de `train2017`, `val2017` y el mini-dataset.
- `dataset/preview_ground_truth.png`: collage visual de referencia con ejemplos anotados (*Ground Truth*) de las 5 clases.

### Inspeccionar el mini-dataset y comparar etiquetas reales vs. predicciones

```bash
# Ver resumen estadístico de dataset/
.venv/bin/python inspect_dataset.py

# Comparar lado a lado Ground Truth vs. vision_model en la imagen índice 0..24
.venv/bin/python inspect_dataset.py --index 0 --compare
```

La comparación se guarda en `outputs/compare_gt_vs_pred.png`.
