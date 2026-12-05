# passo6_modelo_final.py - treina o modelo final e guarda-o (persistencia)
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential, layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

import config as c
from modelo import (construir_extrator, construir_topo, fixar_semente,
                    indices_balanceados, ler_divisao, ler_features,
                    ler_imagens, metricas)
from registo import guardar_folha

# ---- configuracao escolhida no passo 5 (lida do Excel, nao copiada a mao) -------
esc = pd.read_excel(c.EXCEL, sheet_name="5_escolha_final").iloc[0]
UNID, DROP, LR, LOTE = (int(esc.unidades), float(esc.dropout), float(esc.lr),
                        int(esc.lote))
print("Configuração final:", UNID, DROP, LR, LOTE)

f = ler_features()
(Ft, yt), (Fv, yv) = f["treino"], f["validacao"]
idx = indices_balanceados(yt, "under")

# ---- A. quantas epocas? ver o historico na validacao ----------------------------
fixar_semente(c.SEMENTE)
topo = construir_topo(Ft.shape[1], UNID, DROP, LR)
hist = topo.fit(Ft[idx], yt[idx], validation_data=(Fv, yv), epochs=40,
                batch_size=LOTE, verbose=0).history
epocas = int(np.argmin(hist["val_loss"])) + 1
print("Melhor número de épocas:", epocas)
fig, eixos = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, chave in zip(eixos, ("loss", "accuracy")):
    ax.plot(hist[chave], label="treino")
    ax.plot(hist["val_" + chave], label="validação")
    ax.axvline(epocas - 1, ls=":", color="gray")
    ax.set_title(chave)
    ax.set_xlabel("época")
    ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(c.RESULTADOS, "6_historico_topo.png"), dpi=150)

# ---- B. treino definitivo do topo com esse numero de epocas ----------------------
fixar_semente(c.SEMENTE)
topo = construir_topo(Ft.shape[1], UNID, DROP, LR)
topo.fit(Ft[idx], yt[idx], epochs=epocas, batch_size=LOTE, verbose=0)
r = metricas(yv, topo.predict(Fv, verbose=0))
print("Validação:", r)
guardar_folha("6_modelo_final", pd.DataFrame([{
    "unidades": UNID, "dropout": DROP, "lr": LR, "lote": LOTE, "epocas": epocas,
    "parametros_treinaveis": topo.count_params(), **r}]))

# ---- C. modelo completo = extrator congelado + topo treinado ----------------------
# entrada: imagem 224x224 ja passada por preprocess_input (feito em prever.py)
modelo = Sequential([layers.Input((c.LADO, c.LADO, 3)), construir_extrator(), topo],
                    name="clothsort")
destino = os.path.join(c.MODELO, "clothsort.keras")
modelo.save(destino)
with open(os.path.join(c.MODELO, "classes.json"), "w", encoding="utf-8") as fj:
    json.dump({"classes": c.CLASSES, "lado": c.LADO, "epocas_topo": epocas},
              fj, ensure_ascii=False, indent=2)

# ---- D. provas: o ficheiro relido preve o mesmo que as features + topo -----------
va = ler_divisao().query("conjunto == 'validacao'")
X = preprocess_input(ler_imagens(va["id"].iloc[:32]).astype("float32"))
lido = tf.keras.models.load_model(destino)
assert np.allclose(lido.predict(X, verbose=0), topo.predict(Fv[:32], verbose=0),
                   atol=1e-4)
print(f"Modelo guardado em {destino} ({os.path.getsize(destino) / 1e6:.1f} MB)")