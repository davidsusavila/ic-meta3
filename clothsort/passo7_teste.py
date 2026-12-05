# passo7_teste.py - UMA unica avaliacao no conjunto de teste (correr so no fim!)
import os
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

import config as c
from modelo import extrair_features, ler_divisao, ler_imagens
from registo import guardar_folha

d = ler_divisao()
te = d[d.conjunto == "teste"].reset_index(drop=True)
y = te["y"].to_numpy()
X = ler_imagens(te["id"])
final = tf.keras.models.load_model(os.path.join(c.MODELO, "clothsort.keras"))
cnn = tf.keras.models.load_model(os.path.join(c.MODELO, "cnn.keras"))
mlp = joblib.load(os.path.join(c.MODELO, "mlp.joblib"))
PROB = {
    "MLP (metas 1/2)": mlp.predict_proba(
        ler_imagens(te["id"], 32).reshape(len(te), -1) / 255.0),
    "CNN de raiz": cnn.predict(ler_imagens(te["id"], 64) / 255.0, verbose=0),
    # em blocos, porque 2782 imagens em float32 ocupariam 1,7 GB de RAM
    "Transfer learning": extrair_features(final, preprocess_input, te["id"]),
}


def avaliar(y, prob):
    """Todas as metricas, globais e por classe."""
    n = len(c.CLASSES)
    pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(n))
    p, r, f1, sup = precision_recall_fscore_support(y, pred, labels=range(n),
                                                    zero_division=0)
    # especificidade da classe k = TN / (TN + FP), "k contra todas as outras"
    fp = cm.sum(0) - np.diag(cm)
    tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    esp = tn / (tn + fp)
    acc = np.trace(cm) / cm.sum()
    por_classe = pd.DataFrame({"classe": c.CLASSES, "precision": p, "recall": r,
                               "especificidade": esp, "f1": f1, "n": sup})
    glob = {"accuracy": acc,
            "precision_macro": p.mean(), "recall_macro": r.mean(),
            "especificidade_macro": esp.mean(), "f1_macro": f1.mean(),
            "auc_macro": roc_auc_score(y, prob, multi_class="ovr",
                                       average="macro")}
    return cm, por_classe, glob


linhas = []
for nome, prob in PROB.items():
    cm, por_classe, glob = avaliar(y, prob)
    linhas.append({"modelo": nome, **glob})
    ConfusionMatrixDisplay(cm, display_labels=c.CLASSES).plot(
        cmap="Blues", xticks_rotation=30)
    plt.title(f"{nome} (teste, n={len(y)})")
    plt.tight_layout()
    plt.savefig(os.path.join(c.RESULTADOS, f"7_cm_{nome.split()[0]}.png"), dpi=150)
    plt.close()
tab = pd.DataFrame(linhas)
print(tab.T)
print(por_classe)                                       # do ultimo: transfer learning
guardar_folha("7_teste_global", tab)
guardar_folha("7_teste_por_classe", por_classe)
guardar_folha("7_matriz_confusao",
              pd.DataFrame(cm, index=c.CLASSES, columns=c.CLASSES).reset_index())

# ---- os erros mais confiantes do modelo final ------------------------------------
prob = PROB["Transfer learning"]
pred, conf = prob.argmax(1), prob.max(1)
erros = np.flatnonzero(pred != y)
erros = erros[np.argsort(-conf[erros])][:12]
fig, eixos = plt.subplots(3, 4, figsize=(10, 8))
for ax in eixos.flat:
    ax.axis("off")
for ax, i in zip(eixos.flat, erros):
    ax.imshow(X[i])
    ax.set_title(f"real: {c.CLASSES[y[i]]}\nprev: {c.CLASSES[pred[i]]} "
                 f"({conf[i]:.0%})", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(c.RESULTADOS, "7_erros.png"), dpi=150)

# ---- latencia de uma previsao (o que a aplicacao web vai sentir) -----------------
um = tf.constant(preprocess_input(X[:1].astype("float32")))
final(um, training=False)
t = time.time()
for _ in range(30):
    final(um, training=False)
print(f"Latência: {1000 * (time.time() - t) / 30:.0f} ms por imagem")

# ---- fotos novas, com o codigo da aplicacao: roupa real e imagens "fora" ----------
import prever
m, cl, lado, R, lim_dist = prever.carregar()
LIMIAR = 0.60                                           # igual ao app.py
pastas = [(os.path.join(c.PASTA, "fotos_reais", k), k) for k in c.CLASSES]
pastas.append((os.path.join(c.PASTA, "fotos_fora"), "fora"))
linhas = []
for pasta, real in pastas:
    for nome in sorted(os.listdir(pasta)) if os.path.isdir(pasta) else []:
        prob, dist, estranha = prever.classificar(
            m, cl, lado, R, lim_dist, Image.open(os.path.join(pasta, nome)))
        prevista = max(prob, key=prob.get)
        rejeitada = estranha or prob[prevista] < LIMIAR
        certo = rejeitada if real == "fora" else (prevista == real and not rejeitada)
        linhas.append({"ficheiro": nome, "real": real, "prevista": prevista,
                       "confianca": prob[prevista], "distancia": dist,
                       "rejeitada": rejeitada, "certo": certo})
if linhas:
    novas = pd.DataFrame(linhas)
    print(novas)
    print(novas.groupby(novas["real"] == "fora")["certo"].mean())
    guardar_folha("7_fotos_novas", novas)