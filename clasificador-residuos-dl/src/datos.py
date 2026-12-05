"""Preparación de datos y carga como tf.data.Dataset."""
import os
import shutil
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BATCH_SIZE, CLASES, DATA_DIR, IMG_SIZE, RAIZ, SEED

MAPEO_CLASES = {
    "bouteille": "botella_plastico",
    "brique":    "brick_carton",
    "emballage": "envase_metalico",
    "ordure":    "basura_general",
    "papier":    "papel_carton",
    "verre":     "vidrio",
}


def nombre_clase(carpeta: str) -> str:
    limpio = unicodedata.normalize("NFKD", carpeta).encode("ascii", "ignore").decode().lower()
    for prefijo, clase in MAPEO_CLASES.items():
        if limpio.startswith(prefijo):
            return clase
    raise ValueError(f"Carpeta no reconocida: {carpeta!r}")


def _buscar_base(path) -> Path:
    for root, dirs, _ in os.walk(path):
        if "entrainement" in dirs and "test" in dirs:
            return Path(root)
    raise FileNotFoundError("No se encontró la carpeta con 'entrainement' y 'test'")


def preparar_datos(splits_csv=RAIZ / "reports" / "splits.csv", out_dir=DATA_DIR, data_path=None):
    """Reconstruye data/procesado/{train,val,test}/{clase}/ a partir de splits.csv.

    Así el notebook de entrenamiento usa exactamente la misma división (sin duplicados)
    que se generó en 01_exploracion_datos.ipynb, sin tener que repetir la limpieza.
    """
    out_dir = Path(out_dir)
    splits = pd.read_csv(splits_csv)
    if out_dir.exists() and sum(1 for _ in out_dir.rglob("*.*")) >= len(splits):
        print(f"Datos ya preparados en {out_dir}")
        return out_dir

    if data_path is None:
        import kagglehub
        data_path = kagglehub.dataset_download("manonstr/tipe-webscraping")
    base = _buscar_base(data_path)

    # Índice (split_original, clase, archivo) -> ruta real en disco
    indice = {}
    for split_orig, etiqueta in [("entrainement", "train"), ("test", "test")]:
        for carpeta in os.listdir(base / split_orig):
            clase = nombre_clase(carpeta)
            for f in os.listdir(base / split_orig / carpeta):
                indice[(etiqueta, clase, f)] = base / split_orig / carpeta / f

    if out_dir.exists():
        shutil.rmtree(out_dir)
    faltantes = 0
    for fila in splits.itertuples():
        origen = indice.get((fila.split_original, fila.clase, fila.archivo))
        if origen is None:
            faltantes += 1
            continue
        destino = out_dir / fila.split / fila.clase
        destino.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origen, destino / fila.archivo_nuevo)

    for s in ["train", "val", "test"]:
        total = sum(len(os.listdir(out_dir / s / c)) for c in os.listdir(out_dir / s))
        print(f"{s:5s}: {total} imágenes")
    if faltantes:
        print(f"Aviso: {faltantes} imágenes de splits.csv no se encontraron en el dataset descargado")
    return out_dir


def cargar_datasets(data_dir=DATA_DIR, img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    """Devuelve (train, val, test) como tf.data.Dataset con etiquetas enteras.

    Las imágenes salen en rango 0-255; cada modelo hace su propio reescalado
    internamente, así el modelo guardado acepta la imagen "tal cual".
    """
    import tensorflow as tf

    data_dir = Path(data_dir)
    comunes = dict(image_size=img_size, batch_size=batch_size, label_mode="int", class_names=CLASES)
    train = tf.keras.utils.image_dataset_from_directory(data_dir / "train", shuffle=True, seed=SEED, **comunes)
    val = tf.keras.utils.image_dataset_from_directory(data_dir / "val", shuffle=False, **comunes)
    test = tf.keras.utils.image_dataset_from_directory(data_dir / "test", shuffle=False, **comunes)

    autotune = tf.data.AUTOTUNE
    train = train.cache().shuffle(1000, seed=SEED).prefetch(autotune)
    val = val.cache().prefetch(autotune)
    test = test.cache().prefetch(autotune)
    return train, val, test


def pesos_por_clase(data_dir=DATA_DIR):
    """Pesos inversamente proporcionales a la frecuencia de cada clase en train."""
    conteos = np.array([len(os.listdir(Path(data_dir) / "train" / c)) for c in CLASES])
    pesos = conteos.sum() / (len(CLASES) * conteos)
    return {i: float(p) for i, p in enumerate(pesos)}
