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

## Estructura del repositorio

```
├── notebooks/
│   └── 01_exploracion_datos.ipynb   # carga, limpieza, duplicados, splits y EDA
├── src/                             # código reutilizable
├── app/                             # interfaz de predicción (Gradio)
├── models/                          # modelos entrenados (no se suben)
├── reports/figures/                 # gráficas generadas
├── data/                            # datos procesados (no se suben)
└── requirements.txt
```

## Cómo ejecutar

Los notebooks están pensados para **Google Colab** con GPU (Entorno de ejecución → Cambiar tipo de entorno → GPU T4).

```bash
pip install -r requirements.txt
```

El dataset se descarga automáticamente con `kagglehub` (no requiere credenciales para datasets públicos).

## Avance

- [x] Selección del problema y dataset
- [x] Limpieza, detección de duplicados y división de datos
- [ ] Modelo base (CNN propia)
- [ ] Mejoras: data augmentation, regularización, ajuste de hiperparámetros
- [ ] Transfer learning (MobileNetV2 / EfficientNet) y fine-tuning
- [ ] Evaluación en test: matriz de confusión, classification report
- [ ] Interfaz de predicción
