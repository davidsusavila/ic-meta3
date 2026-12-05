# prever.py - carregar o modelo e classificar uma imagem (sem nada de interface)
import json
import os

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo")


def carregar():
    modelo = tf.keras.models.load_model(os.path.join(PASTA, "clothsort.keras"))
    with open(os.path.join(PASTA, "classes.json"), encoding="utf-8") as f:
        info = json.load(f)
    ref = np.load(os.path.join(PASTA, "referencias.npz"))
    return modelo, info["classes"], info["lado"], ref["R"], float(ref["limiar"])


def preparar(imagem, lado):
    """Exatamente o mesmo tratamento que as imagens de treino receberam."""
    imagem = ImageOps.exif_transpose(imagem)            # fotos de telemovel rodadas
    imagem = imagem.convert("RGB")                      # PNG transparente, cinzentos...
    return imagem.resize((lado, lado))


def classificar(modelo, classes, lado, R, limiar, imagem):
    x = np.asarray(preparar(imagem, lado), dtype="float32")[None]   # (1,224,224,3)
    x = preprocess_input(x)                             # [0,255] -> [-1,1], como no treino
    extrator, topo = modelo.layers[0], modelo.layers[-1]
    f = extrator.predict(x, verbose=0)                  # as 1280 features
    p = topo.predict(f, verbose=0)[0]                   # as 5 probabilidades
    dist = float(np.sqrt(((R - f) ** 2).sum(axis=1).min()))
    return dict(zip(classes, p.astype(float))), dist, dist > limiar


if __name__ == "__main__":                              # teste rapido na consola
    import sys
    m, cl, lado, R, lim = carregar()
    print(classificar(m, cl, lado, R, lim, Image.open(sys.argv[1])))