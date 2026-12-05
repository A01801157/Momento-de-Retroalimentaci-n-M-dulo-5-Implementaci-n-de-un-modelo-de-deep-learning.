"""Gráficas y métricas para evaluar y comparar modelos."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .config import CLASES, FIG_DIR


def graficar_historial(historiales, titulo, archivo=None):
    """Curvas de pérdida y accuracy (train vs val). Acepta uno o varios History concatenados."""
    if not isinstance(historiales, (list, tuple)):
        historiales = [historiales]
    claves = ["loss", "val_loss", "accuracy", "val_accuracy"]
    h = {k: sum((list(x.history[k]) for x in historiales), []) for k in claves}
    epocas = range(1, len(h["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, m in zip(axes, ["loss", "accuracy"]):
        ax.plot(epocas, h[m], label="train")
        ax.plot(epocas, h[f"val_{m}"], label="validación")
        ax.set_title(f"{titulo} · {m}"); ax.set_xlabel("época"); ax.legend()
    if len(historiales) > 1:                           # marca dónde empieza el fine-tuning
        corte = len(historiales[0].history["loss"])
        for ax in axes:
            ax.axvline(corte + 0.5, color="gray", ls="--")
    plt.tight_layout()
    if archivo:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIG_DIR / archivo, dpi=100, bbox_inches="tight")
    plt.show()


def diagnostico(historial):
    """Resumen numérico + interpretación automática de sobre/subajuste."""
    h = historial.history
    mejor = int(np.argmin(h["val_loss"]))
    acc_tr, acc_val = h["accuracy"][mejor], h["val_accuracy"][mejor]
    brecha = acc_tr - acc_val
    print(f"Mejor época: {mejor + 1} de {len(h['loss'])}")
    print(f"accuracy train = {acc_tr:.3f} | accuracy val = {acc_val:.3f} | brecha = {brecha:+.3f}")
    if brecha > 0.10:
        print("→ Sobreajuste: el modelo memoriza train y no generaliza. Conviene regularizar / aumentar datos.")
    elif acc_val < 0.6:
        print("→ Subajuste: el modelo no tiene capacidad suficiente o necesita más entrenamiento.")
    else:
        print("→ Ajuste razonable entre train y validación.")
    return dict(mejor_epoca=mejor + 1, acc_train=acc_tr, acc_val=acc_val, brecha=brecha)


def predecir_dataset(modelo, dataset):
    # Un solo recorrido: train_ds se baraja en cada pasada, así etiquetas y predicciones quedan alineadas
    ys, ps = [], []
    for x, y in dataset:
        ys.append(y.numpy())
        ps.append(modelo.predict_on_batch(x))
    y_true, probs = np.concatenate(ys), np.concatenate(ps)
    return y_true, probs.argmax(axis=1), probs


def metricas(modelo, dataset):
    y_true, y_pred, _ = predecir_dataset(modelo, dataset)
    return dict(accuracy=accuracy_score(y_true, y_pred),
                f1_macro=f1_score(y_true, y_pred, average="macro"))


def tabla_comparativa(resultados):
    """resultados: {nombre: dict(...)} → DataFrame ordenado por f1_macro en validación."""
    return pd.DataFrame(resultados).T.sort_values("f1_macro_val", ascending=False).round(3)


def reporte_y_matriz(modelo, dataset, titulo="Test", archivo=None):
    y_true, y_pred, probs = predecir_dataset(modelo, dataset)
    print(classification_report(y_true, y_pred, target_names=CLASES, digits=3))

    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASES)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    anot = np.array([[f"{n}\n{p:.0%}" for n, p in zip(fila_n, fila_p)] for fila_n, fila_p in zip(cm, cm_norm)])
    sns.heatmap(cm_norm, annot=anot, fmt="", cmap="Blues", xticklabels=CLASES, yticklabels=CLASES,
                vmin=0, vmax=1, cbar=False, ax=ax)
    ax.set_xlabel("Predicción"); ax.set_ylabel("Clase real"); ax.set_title(f"Matriz de confusión · {titulo}")
    plt.xticks(rotation=30, ha="right"); plt.yticks(rotation=0); plt.tight_layout()
    if archivo:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIG_DIR / archivo, dpi=100, bbox_inches="tight")
    plt.show()

    # Confusiones más frecuentes (fuera de la diagonal)
    pares = [(CLASES[i], CLASES[j], cm[i, j]) for i in range(len(CLASES)) for j in range(len(CLASES))
             if i != j and cm[i, j] > 0]
    pares.sort(key=lambda t: -t[2])
    print("Confusiones más frecuentes (real → predicho):")
    for real, pred, n in pares[:5]:
        print(f"  {real:17s} → {pred:17s}: {n}")
    return y_true, y_pred, probs


def mostrar_errores(dataset, y_true, y_pred, probs, n=12, archivo=None):
    """Muestra imágenes mal clasificadas para entender por qué falla el modelo."""
    imgs = np.concatenate([x.numpy() for x, _ in dataset])
    errores = np.nonzero(y_true != y_pred)[0]
    if len(errores) == 0:
        print("Sin errores"); return
    errores = errores[np.argsort(-probs[errores].max(axis=1))][:n]   # los errores más "seguros" primero
    cols = 4
    filas = int(np.ceil(len(errores) / cols))
    fig, axes = plt.subplots(filas, cols, figsize=(3.2 * cols, 3.4 * filas), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, errores):
        ax.imshow(imgs[i].astype("uint8"))
        ax.set_title(f"real: {CLASES[y_true[i]]}\npred: {CLASES[y_pred[i]]} ({probs[i].max():.0%})", fontsize=8)
    plt.tight_layout()
    if archivo:
        plt.savefig(FIG_DIR / archivo, dpi=100, bbox_inches="tight")
    plt.show()
