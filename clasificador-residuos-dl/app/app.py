"""Interfaz web de predicción con Gradio.

Uso local:   python app/app.py
En Colab:    se lanza desde el notebook 02 con share=True (genera un enlace público temporal).
"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CONTENEDOR, MODELO_FINAL   # noqa: E402
from src.predecir import cargar_modelo, predecir   # noqa: E402


def crear_interfaz(ruta_modelo=MODELO_FINAL):
    modelo = cargar_modelo(ruta_modelo)

    def clasificar(imagen):
        if imagen is None:
            return {}, "Sube una imagen para clasificarla."
        res = predecir(imagen, modelo)
        clase, prob = next(iter(res.items()))
        texto = f"### {clase.replace('_', ' ').capitalize()} ({prob:.0%})\n**Dónde tirarlo:** {CONTENEDOR[clase]}"
        if prob < 0.5:
            texto += "\n\n_Confianza baja: el modelo no está seguro, revisa la imagen._"
        return res, texto

    ejemplos_dir = Path(__file__).parent / "ejemplos"
    ejemplos = sorted(str(p) for p in ejemplos_dir.glob("*.jpg")) if ejemplos_dir.exists() else None

    return gr.Interface(
        fn=clasificar,
        inputs=gr.Image(type="pil", label="Foto del residuo"),
        outputs=[gr.Label(num_top_classes=3, label="Probabilidades"), gr.Markdown()],
        title="♻️ Clasificador de residuos",
        description="Sube una foto de un residuo y el modelo indica en qué categoría de reciclaje va "
                    "(botella de plástico, brick, envase metálico, papel/cartón, vidrio o basura general).",
        examples=ejemplos,
        flagging_mode="never",
    )


if __name__ == "__main__":
    crear_interfaz().launch(share="--share" in sys.argv)
