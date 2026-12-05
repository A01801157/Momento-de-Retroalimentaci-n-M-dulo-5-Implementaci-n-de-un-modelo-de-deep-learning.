"""Predicción por consola.

Uso:
    python -m src.predecir ruta/a/imagen.jpg
    python -m src.predecir ruta/a/carpeta/ --top 3
    python -m src.predecir foto.jpg --modelo models/mejor_modelo.keras
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .config import CLASES, CONTENEDOR, IMG_SIZE, MODELO_FINAL

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
_modelo_cache = {}


def cargar_modelo(ruta=MODELO_FINAL):
    ruta = Path(ruta)
    if ruta not in _modelo_cache:
        if not ruta.exists():
            raise FileNotFoundError(
                f"No existe el modelo {ruta}. Entrénalo con notebooks/02_entrenamiento_evaluacion.ipynb "
                "y copia mejor_modelo.keras a la carpeta models/.")
        from tensorflow import keras
        _modelo_cache[ruta] = keras.models.load_model(ruta)
    return _modelo_cache[ruta]


def preparar_imagen(imagen):
    """Acepta una ruta, una PIL.Image o un arreglo numpy y devuelve un lote (1, 224, 224, 3) en 0-255."""
    if isinstance(imagen, (str, Path)):
        imagen = Image.open(imagen)
    elif isinstance(imagen, np.ndarray):
        imagen = Image.fromarray(imagen.astype("uint8"))
    imagen = imagen.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    return np.asarray(imagen, dtype="float32")[None, ...]


def predecir(imagen, modelo=None):
    """Devuelve {clase: probabilidad} ordenado de mayor a menor."""
    modelo = modelo or cargar_modelo()
    probs = modelo.predict(preparar_imagen(imagen), verbose=0)[0]
    orden = np.argsort(-probs)
    return {CLASES[i]: float(probs[i]) for i in orden}


def main(argv=None):
    p = argparse.ArgumentParser(description="Clasifica imágenes de residuos en 6 categorías de reciclaje.")
    p.add_argument("rutas", nargs="+", help="Imagen(es) o carpeta(s) con imágenes")
    p.add_argument("--modelo", default=str(MODELO_FINAL), help="Ruta al modelo .keras")
    p.add_argument("--top", type=int, default=3, help="Cuántas clases mostrar por imagen")
    args = p.parse_args(argv)

    archivos = []
    for r in map(Path, args.rutas):
        if r.is_dir():
            archivos += sorted(f for f in r.rglob("*") if f.suffix.lower() in EXTENSIONES)
        elif r.exists():
            archivos.append(r)
        else:
            print(f"No existe: {r}", file=sys.stderr)
    if not archivos:
        print("No se encontraron imágenes.", file=sys.stderr)
        return 1

    modelo = cargar_modelo(args.modelo)
    for f in archivos:
        res = predecir(f, modelo)
        clase, prob = next(iter(res.items()))
        print(f"\n{f.name}")
        print(f"  Predicción: {clase} ({prob:.1%})  →  {CONTENEDOR[clase]}")
        for c, pr in list(res.items())[:args.top]:
            print(f"    {c:17s} {pr:6.1%}  {'█' * int(pr * 30)}")
        if prob < 0.5:
            print("  Aviso: confianza baja, revisa la imagen manualmente.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
