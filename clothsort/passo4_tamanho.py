# passo4_tamanho.py - efeito do balanceamento e do tamanho do conjunto de treino
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

import config as c
from modelo import (construir_topo, fixar_semente, indices_balanceados,
                    ler_features, metricas)
from registo import guardar_folha

f = ler_features()
(Xt, yt), (Xv, yv) = f["treino"], f["validacao"]
EPOCAS = 20


def treinar(X, y, semente):
    fixar_semente(semente)
    topo = construir_topo(X.shape[1])
    t = time.time()
    topo.fit(X, y, epochs=EPOCAS, batch_size=32, verbose=0)
    prob = topo.predict(Xv, verbose=0)
    r = {"n_treino": len(y), "t_treino_s": time.time() - t, **metricas(yv, prob)}
    r["f1_pior_classe"] = f1_score(yv, prob.argmax(1), average=None).min()
    r["acc_treino"] = metricas(y, topo.predict(X, verbose=0))["accuracy"]
    return r


# ---- A. estrategias de balanceamento ------------------------------------------
linhas = []
for s in range(c.REPETICOES):
    u, o = indices_balanceados(yt, "under", s), indices_balanceados(yt, "over", s)
    for nome, (X, y) in {"sem balanceamento": (Xt, yt),
                         "undersampling": (Xt[u], yt[u]),
                         "oversampling": (Xt[o], yt[o])}.items():
        linhas.append({"estrategia": nome, "semente": s, **treinar(X, y, s)})
        print(linhas[-1])
bal = pd.DataFrame(linhas)
guardar_folha("4_balanceamento", bal)
print(bal.groupby("estrategia")[["n_treino", "f1_macro", "f1_pior_classe",
                                 "t_treino_s"]].mean())

# ---- B. tamanho do treino (sobre o treino balanceado por undersampling) -------
linhas = []
for s in range(c.REPETICOES):
    idx = indices_balanceados(yt, "under", s)
    for fracao in (0.05, 0.10, 0.25, 0.50, 0.75, 1.00):
        if fracao < 1:      # stratify mantem a mesma proporcao de classes
            sub, _ = train_test_split(idx, train_size=fracao, stratify=yt[idx],
                                      random_state=s)
        else:
            sub = idx
        linhas.append({"fracao": fracao, "semente": s,
                       **treinar(Xt[sub], yt[sub], s)})
        print(linhas[-1])
tam = pd.DataFrame(linhas)
guardar_folha("4_tamanho_treino", tam)

m = tam.groupby("n_treino")[["f1_macro", "acc_treino", "accuracy"]].agg(["mean",
                                                                         "std"])
plt.figure(figsize=(7, 4))
plt.errorbar(m.index, m["f1_macro"]["mean"], m["f1_macro"]["std"], marker="o",
             capsize=4, label="F1 macro (validação)")
plt.plot(m.index, m["acc_treino"]["mean"], "--s", label="Accuracy (treino)")
plt.xlabel("n.º de imagens de treino")
plt.ylabel("desempenho")
plt.title("Impacto do tamanho do treino (média ± desvio-padrão)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(c.RESULTADOS, "4_tamanho_treino.png"), dpi=150)