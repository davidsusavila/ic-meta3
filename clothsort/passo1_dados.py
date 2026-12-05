# passo1_dados.py - prepara o dataset: filtra, limpa, redimensiona e divide
import hashlib
import io
import os
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupKFold

import config as c
from registo import guardar_folha

# ---- 1. abrir o ZIP sem o extrair -------------------------------------------
z = zipfile.ZipFile(c.ZIP_KAGGLE)
todos = z.namelist()
# o ZIP traz o dataset DUAS vezes; ficamos com uma unica copia do CSV e das imagens
nome_csv = min((n for n in todos if n.endswith("styles.csv")), key=len)
raiz = os.path.dirname(nome_csv) + "/images/"
caminho = {int(n[len(raiz):-4]): n for n in todos
           if n.startswith(raiz) and n.endswith(".jpg")}

# ---- 2. filtrar as classes ---------------------------------------------------
df = pd.read_csv(z.open(nome_csv), on_bad_lines="skip")
df = df.dropna(subset=["id", "articleType"])
df = df[df["articleType"].isin(c.CLASSES)].copy()
df["id"] = df["id"].astype(int)
print("Linhas no CSV para as classes escolhidas:", len(df))

# ---- 3. ler, verificar a qualidade e gravar em 224x224 -----------------------
linhas = []
problemas = {"sem ficheiro": 0, "corrompida": 0, "quase uniforme": 0}
for i, (_, l) in enumerate(df.iterrows()):
    if i % 1000 == 0:
        print(f"  {i}/{len(df)}")
    if l["id"] not in caminho:
        problemas["sem ficheiro"] += 1
        continue
    try:
        img = Image.open(io.BytesIO(z.read(caminho[l["id"]])))
        largura, altura = img.size
        img.draft("RGB", (c.LADO * 2, c.LADO * 2))     # leitura rapida de JPEG grande
        img = img.convert("RGB")
        img = img.resize((c.LADO, c.LADO))             # 224x224, como pede a rede
    except Exception as erro:                          # contamos e mostramos o erro
        problemas["corrompida"] += 1
        print("  erro em", l["id"], erro)
        continue
    pixels = np.asarray(img)
    if pixels.std() < 5:                               # imagem praticamente lisa
        problemas["quase uniforme"] += 1
        continue
    img.save(os.path.join(c.IMAGENS, f"{l['id']}.jpg"), quality=95)
    linhas.append({"id": l["id"], "classe": l["articleType"],
                   "grupo": str(l["productDisplayName"]).strip().lower(),
                   "largura": largura, "altura": altura,
                   "md5": hashlib.md5(pixels.tobytes()).hexdigest()})
dados = pd.DataFrame(linhas)

# ---- 4. remover duplicados exatos --------------------------------------------
# mesma imagem com classes diferentes = etiqueta ambigua -> remover todas
ambiguas = dados.groupby("md5")["classe"].transform("nunique") > 1
problemas["etiqueta ambigua"] = int(ambiguas.sum())
dados = dados[~ambiguas]
antes = len(dados)
dados = dados.drop_duplicates("md5").reset_index(drop=True)
problemas["duplicado exato"] = antes - len(dados)
print("Problemas encontrados:", problemas)

# ---- 5. dividir em treino / validacao / teste (60/20/20) ---------------------
# GroupKFold (slides 04): o mesmo produto nunca aparece em dois conjuntos
gkf = GroupKFold(n_splits=5, shuffle=True, random_state=c.SEMENTE)
dados["conjunto"] = "treino"
for k, (_, idx) in enumerate(gkf.split(dados, dados["classe"], dados["grupo"])):
    if k == 0:
        dados.loc[idx, "conjunto"] = "teste"
    elif k == 1:
        dados.loc[idx, "conjunto"] = "validacao"

# provas de que os conjuntos sao independentes
for a, b in (("treino", "validacao"), ("treino", "teste"), ("validacao", "teste")):
    ga = set(dados.loc[dados.conjunto == a, "grupo"])
    gb = set(dados.loc[dados.conjunto == b, "grupo"])
    assert not ga & gb, f"fuga de dados entre {a} e {b}"

# o GroupKFold nao garante as proporcoes: confirmamos (devem ser ~iguais)
prop = pd.crosstab(dados["classe"], dados["conjunto"], normalize="columns")
print("Proporcao de cada classe em cada conjunto:\n", prop.round(3))

dados.to_csv(os.path.join(c.DADOS, "divisao.csv"), index=False)

# ---- 6. tabelas e grafico ----------------------------------------------------
tab = (dados.pivot_table(index="classe", columns="conjunto", values="id",
                         aggfunc="count").reindex(c.CLASSES).reset_index())
tab["total"] = tab[["treino", "validacao", "teste"]].sum(axis=1)
print(tab)
guardar_folha("1_divisao", tab)
guardar_folha("1_qualidade", pd.DataFrame(problemas.items(),
                                          columns=["problema", "n"]))
tab.set_index("classe")[["treino", "validacao", "teste"]].plot.bar(stacked=True)
plt.ylabel("n.º de imagens")
plt.title("Distribuição das classes (antes do balanceamento)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(c.RESULTADOS, "1_distribuicao.png"), dpi=150)