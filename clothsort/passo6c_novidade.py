# passo6c_novidade.py - distancia ao exemplo de treino mais proximo (ideia do k-NN)
import os

import numpy as np
import pandas as pd

import config as c
from modelo import indices_balanceados, ler_features
from registo import guardar_folha

f = ler_features()
(Ft, yt), (Fv, yv) = f["treino"], f["validacao"]
R = Ft[indices_balanceados(yt, "under")]          # 1785 exemplos de referencia


def distancia_minima(F, R):
    """Distancia euclidiana de cada linha de F ao vizinho mais proximo em R."""
    r2 = (R ** 2).sum(axis=1)
    resultado = []
    for i in range(0, len(F), 500):                # em blocos, para poupar memoria
        B = F[i:i + 500]
        d2 = (B ** 2).sum(axis=1)[:, None] - 2 * B @ R.T + r2[None, :]
        resultado.append(np.sqrt(np.maximum(d2.min(axis=1), 0)))
    return np.concatenate(resultado)


dv = distancia_minima(Fv, R)                       # roupa verdadeira (validacao)
linhas = [{"percentil": q, "distancia": np.percentile(dv, q),
           "roupa_rejeitada_%": 100 - q} for q in (90, 95, 99, 99.5)]
tab = pd.DataFrame(linhas)
print(tab.round(3))
guardar_folha("6c_novidade", tab)

limiar = float(np.percentile(dv, 99))              # rejeita 1% da roupa verdadeira
np.savez_compressed(os.path.join(c.MODELO, "referencias.npz"), R=R, limiar=limiar)
print(f"Limiar de distância: {limiar:.3f}")