# Clasificador de residuos con Deep Learning

Clasificación de imágenes de residuos en 6 categorías de reciclaje usando redes neuronales convolucionales (Keras + TensorFlow).

## Problema

Separar correctamente la basura es el primer paso para que el reciclaje funcione. Un error común es tirar envases en el contenedor equivocado, lo que contamina lotes completos de material reciclable. El objetivo de este proyecto es entrenar un modelo que, a partir de una foto de un residuo, indique a qué categoría pertenece.

## Dataset

**TIPE webscraping** — [kaggle.com/datasets/manonstr/tipe-webscraping](https://www.kaggle.com/datasets/manonstr/tipe-webscraping)

Imágenes obtenidas por web scraping, con fondos, tamaños y ángulos variados (no son fotos de estudio). Las carpetas originales están en francés; en este proyecto se renombran al español:

| Carpeta original | Clase en el proyecto | Descripción | Imágenes (train original) |
|---|---|---|---|
| Bouteille_plastique | `botella_plastico` | Botellas de plástico | 1439 |
| Brique_en_carton | `brick_carton` | Envases tipo Tetra Pak | 1049 |
| Emballage_metallique | `envase_metalico` | Latas y envases metálicos | 1217 |
| Ordure_ménagère | `basura_general` | Residuos no reciclables | 1050 |
| Papier_Carton | `papel_carton` | Papel y cartón | 1046 |
| Verre | `vidrio` | Vidrio | 1232 |

El dataset original trae 7,033 imágenes de entrenamiento y solo 157 de prueba (algunas clases con 10–15 imágenes), por lo que se re-divide (ver abajo).

## Preparación de datos (`notebooks/01_exploracion_datos.ipynb`)

1. **Corrección de nombres**: la carpeta `Ordure_ménagère` viene con la codificación dañada; todas las clases se mapean a nombres en español sin acentos.
2. **Imágenes corruptas**: se verifican con PIL y se descartan las que no abren.
3. **Duplicados**: al ser datos de web scraping hay imágenes repetidas. Se detectan duplicados exactos (hash MD5) y casi-duplicados (hash perceptual, distancia de Hamming ≤ 4) y se conserva una sola copia de cada grupo. Esto evita que una misma imagen quede en entrenamiento y en prueba, lo que inflaría las métricas.
4. **Nueva división estratificada 70 / 15 / 15** (train / validación / test) sobre todas las imágenes limpias. El test original de 157 imágenes es demasiado pequeño para dar métricas confiables por clase.

## Entrenamiento y evaluación (`notebooks/02_entrenamiento_evaluacion.ipynb`)

Proceso iterativo: se parte de una aproximación inicial, se evalúa y cada ajuste responde a lo observado en el paso anterior. Todos los modelos se comparan en **validación**; el **test** se usa una sola vez con el modelo elegido.

| # | Modelo | Ajuste y motivo |
|---|---|---|
| 1 | CNN base (desde cero) | Aproximación inicial sin regularización → referencia. Se espera sobreajuste. |
| 2 | CNN mejorada | Data augmentation, BatchNorm, L2, Dropout, GlobalAveragePooling y pesos por clase para reducir el sobreajuste. |
| 3 | MobileNetV2 (transfer learning) | Con ~3,300 imágenes es difícil aprender desde cero: se reutilizan características de ImageNet. |
| 4 | MobileNetV2 + fine-tuning | Se descongelan las capas superiores con tasa de aprendizaje 1e-5. |

Para cada modelo se generan curvas de pérdida/accuracy, un diagnóstico de sobre/subajuste y una tabla comparativa (`reports/comparacion_modelos.csv`). El modelo final se evalúa en test con *classification report*, matriz de confusión y revisión de imágenes mal clasificadas.

### Resultados

| Modelo | Accuracy val | F1 macro val | Brecha train–val |
|---|---|---|---|
| CNN base (aproximación inicial) | 0.655 | 0.658 | 0.233 |
| CNN mejorada (augmentation + regularización) | 0.614 | 0.618 | 0.053 |
| MobileNetV2 (transfer learning) | 0.962 | 0.965 | 0.021 |
| **MobileNetV2 + fine-tuning** | **0.972** | **0.974** | **0.018** |

**Modelo final en test (716 imágenes):** accuracy = **0.947** · F1 macro = **0.949**

- La CNN base sobreajustaba. La regularización eliminó el sobreajuste pero provocó subajuste, y el salto real vino del transfer learning (+31 puntos sobre la CNN base).
- La confusión más frecuente es entre **plástico transparente y vidrio** (13 de 38 errores en test). Varios errores con alta confianza resultaron ser etiquetas incorrectas del dataset.
- Análisis completo en la sección 11 de `notebooks/02_entrenamiento_evaluacion.ipynb`.

![Comparación de modelos](reports/figures/comparacion_modelos.png)
![Matriz de confusión](reports/figures/matriz_confusion_test.png)

## Predicciones

### Por consola

```bash
python -m src.predecir foto.jpg
python -m src.predecir carpeta_con_fotos/ --top 3
```

Ejemplo de salida:

```
vidrio.jpg
  Predicción: vidrio (97.3%)  →  Contenedor verde (vidrio)
    vidrio             97.3%  █████████████████████████████
    botella_plastico    2.1%
    envase_metalico     0.4%
```

### Interfaz web (Gradio)

```bash
python app/app.py           # local, abre http://127.0.0.1:7860
python app/app.py --share   # además genera un enlace público temporal
```

Se sube una foto del residuo y la interfaz muestra las 3 clases más probables y el contenedor donde debe tirarse. También se lanza al final del notebook 02 en Colab.

## Estructura del repositorio

```
├── notebooks/
│   ├── 01_exploracion_datos.ipynb        # carga, limpieza, duplicados, splits y EDA
│   └── 02_entrenamiento_evaluacion.ipynb # modelos, ajustes, evaluación en test y predicciones
├── src/
│   ├── config.py       # clases, tamaño de imagen y rutas
│   ├── datos.py        # reconstruye los splits y carga los datasets
│   ├── modelos.py      # CNN base, CNN mejorada, MobileNetV2 y fine-tuning
│   ├── evaluacion.py   # curvas, diagnóstico, matriz de confusión, errores
│   └── predecir.py     # predicción por consola
├── app/
│   ├── app.py          # interfaz Gradio
│   └── ejemplos/       # imágenes de test de ejemplo
├── models/
│   └── mejor_modelo.keras   # modelo final (se genera con el notebook 02)
├── reports/
│   ├── splits.csv           # división train/val/test reproducible
│   ├── comparacion_modelos.csv
│   └── figures/
└── requirements.txt
```

## Cómo ejecutar

Los notebooks están pensados para **Google Colab** con GPU (Entorno de ejecución → Cambiar tipo de entorno → GPU T4).

1. `01_exploracion_datos.ipynb` genera `reports/splits.csv` (ya incluido en el repo, no es necesario volver a correrlo).
2. `02_entrenamiento_evaluacion.ipynb` clona el repo, descarga el dataset con `kagglehub` (sin credenciales), reconstruye los splits, entrena y evalúa los modelos y guarda `models/mejor_modelo.keras`. Al final descarga un zip con el modelo y las figuras.
3. Copia `mejor_modelo.keras` a `models/` para usar la consola o la interfaz en local:

```bash
pip install -r requirements.txt
python -m src.predecir app/ejemplos
python app/app.py
```

## Avance

- [x] Selección del problema y dataset
- [x] Limpieza, detección de duplicados y división de datos
- [x] Modelo base (CNN propia)
- [x] Mejoras: data augmentation, regularización, pesos por clase
- [x] Transfer learning (MobileNetV2) y fine-tuning
- [x] Evaluación en test: matriz de confusión, classification report, análisis de errores
- [x] Interfaz de predicción (consola y Gradio)
