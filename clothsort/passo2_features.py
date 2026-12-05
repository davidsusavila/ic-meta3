# passo2_features.py - compara bases pre-treinadas e guarda as features da escolhida
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from tensorflow.keras.applications import (EfficientNetB0, MobileNetV2,
                                           ResNet50V2, efficientnet,
                                           mobilenet_v2, resnet_v2)

import config as c
from modelo import (construir_extrator, extrair_features, fixar_semente,
                    indices_balanceados, ler_divisao, ler_imagens, metricas)
from registo import guardar_folha

fixar_semente(c.SEMENTE)
d = ler_divisao()

# ---- A. comparar arquiteturas (so treino e validacao) -------------------------
treino = d[d.conjunto == "treino"].reset_index(drop=True)
treino = treino.iloc[indices_balanceados(treino["y"].to_numpy())]
val = d[d.conjunto == "validacao"]
yt, yv = treino["y"].to_numpy(), val["y"].to_numpy()
uma_imagem = ler_imagens(val["id"].iloc[:1]).astype("float32")

CANDIDATAS = {"MobileNetV2": (MobileNetV2, mobilenet_v2.preprocess_input),
              "EfficientNetB0": (EfficientNetB0, efficientnet.preprocess_input),
              "ResNet50V2": (ResNet50V2, resnet_v2.preprocess_input)}
linhas = []
for nome, (Rede, pre) in CANDIDATAS.items():
    rede = construir_extrator(Rede)
    t = time.time()
    Ft = extrair_features(rede, pre, treino["id"])
    Fv = extrair_features(rede, pre, val["id"])
    t_extracao = time.time() - t
    # latencia: uma imagem de cada vez, como na aplicacao web
    uma = tf.constant(pre(uma_imagem.copy()))
    rede(uma, training=False)                       # a 1.ª chamada e sempre lenta
    tempos = []
    for _ in range(20):
        t = time.time()
        rede(uma, training=False)
        tempos.append(1000 * (time.time() - t))
    # classificador simples e igual para todas: regressao logistica
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(Ft, yt)
    linhas.append({"arquitetura": nome, "parametros": rede.count_params(),
                   "n_features": Ft.shape[1], "t_extracao_s": t_extracao,
                   "latencia_ms": np.median(tempos),
                   **metricas(yv, clf.predict_proba(Fv))})
    print(linhas[-1])
    del rede
    tf.keras.backend.clear_session()                # liberta a memoria desta rede
guardar_folha("2_arquiteturas", pd.DataFrame(linhas))

# ---- B. features da base escolhida (MobileNetV2), para todas as imagens -------
F = extrair_features(construir_extrator(), mobilenet_v2.preprocess_input, d["id"])
np.savez_compressed(os.path.join(c.DADOS, "features.npz"), X=F,
                    y=d["y"].to_numpy(),
                    conjunto=d["conjunto"].to_numpy().astype(str))
print("features:", F.shape)