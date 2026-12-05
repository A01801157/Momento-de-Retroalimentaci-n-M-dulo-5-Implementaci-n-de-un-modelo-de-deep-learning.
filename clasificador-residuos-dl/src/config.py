"""Constantes compartidas por los notebooks, el script de consola y la app."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

# Mismo orden alfabético que usa keras.utils.image_dataset_from_directory
CLASES = [
    "basura_general",
    "botella_plastico",
    "brick_carton",
    "envase_metalico",
    "papel_carton",
    "vidrio",
]

# Contenedor sugerido para cada clase (se muestra junto a la predicción)
CONTENEDOR = {
    "basura_general":   "Contenedor gris / general (no reciclable)",
    "botella_plastico": "Contenedor amarillo (plásticos y envases)",
    "brick_carton":     "Contenedor amarillo (envases tipo Tetra Pak)",
    "envase_metalico":  "Contenedor amarillo (latas y envases metálicos)",
    "papel_carton":     "Contenedor azul (papel y cartón)",
    "vidrio":           "Contenedor verde (vidrio)",
}

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

DATA_DIR = RAIZ / "data" / "procesado"
MODELS_DIR = RAIZ / "models"
FIG_DIR = RAIZ / "reports" / "figures"
MODELO_FINAL = MODELS_DIR / "mejor_modelo.keras"
