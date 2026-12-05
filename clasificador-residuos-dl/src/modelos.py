"""Arquitecturas que se comparan en 02_entrenamiento_evaluacion.ipynb.

Todas reciben imágenes en rango 0-255 y hacen el reescalado dentro del modelo,
de modo que el archivo .keras guardado se puede usar directamente para predecir.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from .config import CLASES, IMG_SIZE, SEED

N_CLASES = len(CLASES)
FORMA = IMG_SIZE + (3,)


def aumentacion():
    """Data augmentation: solo se aplica durante el entrenamiento."""
    return keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(0.1, seed=SEED),
        layers.RandomZoom(0.15, seed=SEED),
        layers.RandomContrast(0.2, seed=SEED),
    ], name="aumentacion")


def cnn_base():
    """Modelo 1 (aproximación inicial): CNN sencilla desde cero, sin regularización."""
    return keras.Sequential([
        keras.Input(FORMA),
        layers.Rescaling(1 / 255),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(N_CLASES, activation="softmax"),
    ], name="cnn_base")


def cnn_mejorada(l2=1e-4, dropout=0.4):
    """Modelo 2: misma idea pero con augmentation, BatchNorm, L2, Dropout y GlobalAveragePooling."""
    def bloque(x, filtros):
        for _ in range(2):
            x = layers.Conv2D(filtros, 3, padding="same", use_bias=False,
                              kernel_regularizer=regularizers.l2(l2))(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        return layers.MaxPooling2D()(x)

    entrada = keras.Input(FORMA)
    x = aumentacion()(entrada)
    x = layers.Rescaling(1 / 255)(x)
    for f in (32, 64, 128, 256):
        x = bloque(x, f)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    salida = layers.Dense(N_CLASES, activation="softmax")(x)
    return keras.Model(entrada, salida, name="cnn_mejorada")


def transfer_mobilenet(dropout=0.3, weights="imagenet"):
    """Modelo 3: MobileNetV2 preentrenada en ImageNet con la base congelada.

    Devuelve (modelo, base) para poder descongelar capas después (fine-tuning).
    """
    base = keras.applications.MobileNetV2(input_shape=FORMA, include_top=False, weights=weights)
    base.trainable = False

    entrada = keras.Input(FORMA)
    x = aumentacion()(entrada)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)   # MobileNetV2 espera valores en [-1, 1]
    x = base(x, training=False)                     # BatchNorm de la base siempre en modo inferencia
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    salida = layers.Dense(N_CLASES, activation="softmax")(x)
    return keras.Model(entrada, salida, name="mobilenetv2_transfer"), base


def descongelar(base, desde_capa=100):
    """Fine-tuning: entrena solo las capas superiores de la base (las más específicas)."""
    base.trainable = True
    for capa in base.layers[:desde_capa]:
        capa.trainable = False
    for capa in base.layers:            # BatchNorm congeladas siempre: evita "olvidar" ImageNet
        if isinstance(capa, layers.BatchNormalization):
            capa.trainable = False


def compilar(modelo, lr=1e-3):
    modelo.compile(optimizer=keras.optimizers.Adam(lr),
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    return modelo


def callbacks(ruta_checkpoint, paciencia=5):
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=paciencia, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint(str(ruta_checkpoint), monitor="val_loss", save_best_only=True),
    ]
