# passo3_baselines.py - referencias: a MLP das metas 1/2 e uma CNN de raiz
import os
import time

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.neural_network import MLPClassifier
from tensorflow.keras import Sequential, layers

import config as c
from modelo import (fixar_semente, indices_balanceados, ler_divisao,
                    ler_imagens, metricas)
from registo import guardar_folha

d = ler_divisao()
tr = d[d.conjunto == "treino"].reset_index(drop=True)
tr = tr.iloc[indices_balanceados(tr["y"].to_numpy())]
va = d[d.conjunto == "validacao"]
yt, yv = tr["y"].to_numpy(), va["y"].to_numpy()
linhas = []

# ---- A. MLP das metas 1 e 2: 32x32, achatada -> 3072 entradas -----------------
fixar_semente(c.SEMENTE)
Xt = ler_imagens(tr["id"], 32).reshape(len(tr), -1) / 255.0
Xv = ler_imagens(va["id"], 32).reshape(len(va), -1) / 255.0
t = time.time()
mlp = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=50,
                    random_state=c.SEMENTE)
mlp.fit(Xt, yt)
linhas.append({"modelo": "MLP (metas 1/2)", "entrada": "32x32x3",
               "parametros": sum(p.size for p in mlp.coefs_ + mlp.intercepts_),
               "t_treino_s": time.time() - t, "n_treino": len(tr),
               **metricas(yv, mlp.predict_proba(Xv))})
joblib.dump(mlp, os.path.join(c.MODELO, "mlp.joblib"))

# ---- B. CNN de raiz (o que faltou nas metas 1 e 2): 64x64 ---------------------
fixar_semente(c.SEMENTE)
Xt = ler_imagens(tr["id"], 64) / 255.0              # normalizar para [0,1]
Xv = ler_imagens(va["id"], 64) / 255.0
cnn = Sequential([
    layers.Input((64, 64, 3)),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(64, activation="relu"),
    layers.Dense(len(c.CLASSES), activation="softmax"),
])
cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
            metrics=["accuracy"])
cnn.summary()
t = time.time()
cnn.fit(Xt, yt, validation_data=(Xv, yv), epochs=20, batch_size=32, verbose=2)
linhas.append({"modelo": "CNN de raiz", "entrada": "64x64x3",
               "parametros": cnn.count_params(), "t_treino_s": time.time() - t,
               "n_treino": len(tr), **metricas(yv, cnn.predict(Xv, verbose=0))})
cnn.save(os.path.join(c.MODELO, "cnn.keras"))

tab = pd.DataFrame(linhas)
print(tab)
guardar_folha("3_baselines", tab)