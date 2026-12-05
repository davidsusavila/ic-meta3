import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from tensorflow.keras import Sequential, layers, regularizers
from tensorflow.keras.applications import MobileNetV2

import config as c


def fixar_semente(s):
    """Torna as experiencias repetiveis (pesos iniciais, baralhamento, dropout)."""
    random.seed(s)
    np.random.seed(s)
    tf.random.set_seed(s)


# ---------------------------------------------------------------- dados
def ler_divisao():
    d = pd.read_csv(os.path.join(c.DADOS, "divisao.csv"))
    d["y"] = d["classe"].map({nome: i for i, nome in enumerate(c.CLASSES)})
    return d


def ler_imagens(ids, lado=c.LADO):
    """Devolve um array (n, lado, lado, 3) de inteiros 0-255."""
    X = np.empty((len(ids), lado, lado, 3), dtype=np.uint8)
    for i, n in enumerate(ids):
        img = Image.open(os.path.join(c.IMAGENS, f"{n}.jpg")).convert("RGB")
        if lado != c.LADO:
            img = img.resize((lado, lado))
        X[i] = np.asarray(img)
    return X


def ler_features():
    """Features da base pre-treinada (gravadas no passo 2)."""
    f = np.load(os.path.join(c.DADOS, "features.npz"))
    X, y, conjunto = f["X"], f["y"], f["conjunto"]
    return {k: (X[conjunto == k], y[conjunto == k])
            for k in ("treino", "validacao", "teste")}


def indices_balanceados(y, metodo="under", semente=c.SEMENTE):
    """Indices de TREINO balanceados.
    under: todas as classes ficam com o tamanho da mais pequena (sem repeticao)
    over : todas ficam com o tamanho da maior (repetindo exemplos)
    """
    rng = np.random.default_rng(semente)
    contagens = np.bincount(y)
    alvo = contagens.min() if metodo == "under" else contagens.max()
    escolhidos = []
    for classe in range(len(contagens)):
        idx = np.flatnonzero(y == classe)
        if metodo == "under":
            escolhidos.append(rng.choice(idx, alvo, replace=False))
        else:
            extra = rng.choice(idx, alvo - len(idx), replace=True)
            escolhidos.append(np.concatenate([idx, extra]))
    escolhidos = np.concatenate(escolhidos)
    rng.shuffle(escolhidos)
    return escolhidos


# ---------------------------------------------------------------- redes
def construir_extrator(Rede=MobileNetV2):
    """Rede pre-treinada sem o classificador original, congelada.
    A base devolve 7x7x1280 (MobileNetV2); o AveragePooling2D 7x7 faz a media de
    cada mapa e o Flatten transforma o resultado num vetor de 1280 features."""
    base = Rede(weights="imagenet", include_top=False,
                input_shape=(c.LADO, c.LADO, 3))
    base.trainable = False
    return Sequential([layers.Input((c.LADO, c.LADO, 3)), base,
                       layers.AveragePooling2D(pool_size=(7, 7)),
                       layers.Flatten()], name="extrator")

def construir_topo(n_entradas, unidades=128, dropout=0.3, lr=1e-3,
                   ativacao="relu", l2=0.0):
    """Rede densa de classificacao (top layers)."""
    topo = Sequential([
        layers.Input((n_entradas,)),
        layers.Dense(unidades, activation=ativacao,
                     kernel_regularizer=regularizers.l2(l2)),
        layers.Dropout(dropout),
        layers.Dense(len(c.CLASSES), activation="softmax"),
    ], name="topo")
    topo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return topo


def extrair_features(rede, preprocessar, ids, bloco=256):
    """Passa as imagens pela base, em blocos (nunca todas na memoria ao mesmo tempo)."""
    ids = list(ids)
    partes = []
    for i in range(0, len(ids), bloco):
        X = ler_imagens(ids[i:i + bloco]).astype("float32")
        partes.append(rede.predict(preprocessar(X), batch_size=32, verbose=0))
    return np.concatenate(partes)


# ---------------------------------------------------------------- avaliacao
def metricas(y, prob):
    """Accuracy e F1 macro (media simples do F1 das classes)."""
    pred = prob.argmax(axis=1)
    return {"accuracy": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro")}