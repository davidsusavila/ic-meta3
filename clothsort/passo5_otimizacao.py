# passo5_otimizacao.py - hiper-parametros do topo: Grid, Random, PSO e ABA
import itertools
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from SwarmPackagePy import aba

import config as c
from modelo import (construir_topo, fixar_semente, indices_balanceados,
                    ler_features, metricas)
from registo import guardar_folha

f = ler_features()
(Xt, yt), (Xv, yv) = f["treino"], f["validacao"]
idx = indices_balanceados(yt, "under")
Xt, yt = Xt[idx], yt[idx]

DIM = 4                                    # 4 hiper-parametros = 4 dimensoes
UNIDADES = [16, 32, 64, 128, 256]
LOTES = [16, 32, 64, 128]


# ---- codificacao: um ponto em [0,1]^4 -> uma configuracao ----------------------
def descodificar(p):
    p = np.clip(p, 0, 1)
    return {"unidades": UNIDADES[min(int(p[0] * len(UNIDADES)), len(UNIDADES) - 1)],
            "dropout": round(0.6 * float(p[1]), 2),              # 0.0 a 0.6
            "lr": float(f"{10 ** (-4 + 2 * float(p[2])):.2g}"),  # 1e-4 a 1e-2 (log)
            "lote": LOTES[min(int(p[3] * len(LOTES)), len(LOTES) - 1)]}


class OrcamentoEsgotado(Exception):
    pass


class Objetivo:
    """Funcao objetivo com registo, memoria e orcamento fixo de treinos."""

    def __init__(self, metodo, semente):
        self.metodo, self.semente = metodo, semente
        self.memoria, self.linhas = {}, []

    def __call__(self, p):
        cfg = descodificar(p)                           # 1. recebe a configuracao
        chave = tuple(cfg.values())
        if chave in self.memoria:                       # ja treinada: nao gasta orcamento
            return self.memoria[chave]
        if len(self.linhas) >= c.ORCAMENTO:
            raise OrcamentoEsgotado
        estado = np.random.get_state(), random.getstate()
        tf.keras.backend.clear_session()                # nao acumular redes antigas
        fixar_semente(c.SEMENTE)                        # mesmos pesos iniciais p/ todos
        t = time.time()                                 # 2. constroi e treina
        topo = construir_topo(Xt.shape[1], cfg["unidades"], cfg["dropout"], cfg["lr"])
        topo.fit(Xt, yt, epochs=c.EPOCAS_PESQUISA, batch_size=cfg["lote"], verbose=0)
        m = metricas(yv, topo.predict(Xv, verbose=0))   # 3. metrica na validacao
        np.random.set_state(estado[0])                  # devolve o acaso ao algoritmo
        random.setstate(estado[1])
        custo = 1 - m["f1_macro"]
        self.memoria[chave] = custo
        melhor = min([custo] + [l["custo"] for l in self.linhas])
        self.linhas.append({"metodo": self.metodo, "semente": self.semente,
                            "avaliacao": len(self.linhas) + 1, **cfg, **m,
                            "custo": custo, "melhor_custo": melhor,
                            "parametros": topo.count_params(),
                            "tempo_s": time.time() - t})
        return custo                                    # 4. devolve o custo


# ---- os quatro metodos de pesquisa ---------------------------------------------
def grid(obj):
    """Grelha fixa 3 x 2 x 3 x 2 = 36 combinacoes."""
    for p in itertools.product([0.1, 0.5, 0.9], [0.25, 0.75],
                               [0.0, 0.5, 1.0], [0.3, 0.8]):
        obj(np.array(p))


def aleatoria(obj):
    while True:
        obj(np.random.uniform(0, 1, DIM))


def pso(obj, n=6, w=0.7, c1=1.5, c2=1.5, vmax=0.3):
    """PSO global best (algoritmo dos slides teoricos 57-58), em varias dimensoes."""
    x = np.random.uniform(0, 1, (n, DIM))               # posicoes
    v = np.zeros((n, DIM))                              # velocidades
    pbest, pcusto = x.copy(), np.array([obj(p) for p in x])
    g = pcusto.argmin()
    gbest, gcusto = pbest[g].copy(), pcusto[g]
    while True:
        for i in range(n):
            r1, r2 = np.random.rand(DIM), np.random.rand(DIM)
            v[i] = w * v[i] + c1 * r1 * (pbest[i] - x[i]) + c2 * r2 * (gbest - x[i])
            v[i] = np.clip(v[i], -vmax, vmax)
            x[i] = np.clip(x[i] + v[i], 0, 1)
            custo = obj(x[i])
            if custo < pcusto[i]:                       # melhor da propria particula
                pbest[i], pcusto[i] = x[i].copy(), custo
        g = pcusto.argmin()                             # melhor do enxame
        if pcusto[g] < gcusto:
            gbest, gcusto = pbest[g].copy(), pcusto[g]


def abelhas(obj):
    """ABA da SwarmPackagePy; e interrompido quando o orcamento acaba."""
    aba(6, obj, 0, 1, DIM, 1000)


# ---- correr tudo com o MESMO orcamento -----------------------------------------
historico = []
for nome, metodo in {"Grid": grid, "Random": aleatoria,
                     "PSO": pso, "ABA": abelhas}.items():
    for s in range(1 if nome == "Grid" else c.REPETICOES):  # a grelha e determinista
        obj = Objetivo(nome, s)
        np.random.seed(s)
        random.seed(s)
        t = time.time()
        # protecao: um enxame que convergiu pode repetir-se sem gastar orcamento
        chamadas = 0

        def limitado(p):
            global chamadas
            chamadas += 1
            if chamadas > 20 * c.ORCAMENTO:
                raise OrcamentoEsgotado
            return obj(p)

        try:
            metodo(limitado)
        except OrcamentoEsgotado:
            pass
        historico += obj.linhas
        print(f"{nome:7s} semente {s}: {len(obj.linhas)} treinos, "
              f"{chamadas} chamadas, {time.time() - t:.0f} s, "
              f"melhor F1 = {1 - obj.linhas[-1]['melhor_custo']:.4f}")

h = pd.DataFrame(historico)
guardar_folha("5_todas_avaliacoes", h)

# ---- resumo por metodo ---------------------------------------------------------
corridas = h.groupby(["metodo", "semente"]).agg(
    melhor_f1=("f1_macro", "max"), treinos=("avaliacao", "max"),
    tempo_s=("tempo_s", "sum")).reset_index()
resumo = corridas.groupby("metodo").agg(
    f1_media=("melhor_f1", "mean"), f1_dp=("melhor_f1", "std"),
    f1_max=("melhor_f1", "max"), treinos=("treinos", "mean"),
    tempo_medio_s=("tempo_s", "mean")).reset_index()
melhores = h.loc[h.groupby("metodo")["f1_macro"].idxmax(),
                 ["metodo", "unidades", "dropout", "lr", "lote", "f1_macro",
                  "parametros"]]
print(resumo, "\n", melhores)
guardar_folha("5_resumo", resumo)
guardar_folha("5_melhores_config", melhores)

# ---- candidatos finais: repetir os melhores com outras sementes ----------------
# (um unico treino pode ter tido sorte; a media de 3 e mais fiavel)
top = (h.sort_values("f1_macro", ascending=False)
        .drop_duplicates(["unidades", "dropout", "lr", "lote"]).head(5))
linhas = []
for _, r in top.iterrows():
    for s in range(1, c.REPETICOES + 1):
        tf.keras.backend.clear_session()
        fixar_semente(s)
        topo = construir_topo(Xt.shape[1], int(r.unidades), r.dropout, r.lr)
        topo.fit(Xt, yt, epochs=c.EPOCAS_PESQUISA, batch_size=int(r.lote), verbose=0)
        linhas.append({"unidades": int(r.unidades), "dropout": r.dropout, "lr": r.lr,
                       "lote": int(r.lote), "metodo": r.metodo, "semente": s,
                       **metricas(yv, topo.predict(Xv, verbose=0))})
conf = pd.DataFrame(linhas)
guardar_folha("5_confirmacao", conf)
final = (conf.groupby(["unidades", "dropout", "lr", "lote", "metodo"])["f1_macro"]
             .agg(["mean", "std"]).sort_values("mean", ascending=False).reset_index())
print(final)
guardar_folha("5_escolha_final", final)

# ---- sensibilidade: variar UM hiper-parametro de cada vez ----------------------
ref = final.iloc[0]
base = dict(unidades=int(ref.unidades), dropout=float(ref.dropout),
            lr=float(ref.lr), lote=int(ref.lote))
variacoes = {"unidades": [8] + UNIDADES, "dropout": [0.0, 0.2, 0.4, 0.6, 0.8],
             "lr": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1], "lote": [8] + LOTES,
             "ativacao": ["relu", "tanh"], "l2": [0.0, 1e-4, 1e-3, 1e-2, 1e-1]}
linhas = []
for nome, valores in variacoes.items():
    for valor in valores:
        cfg = {**base, nome: valor}
        lote = cfg.pop("lote")
        for s in range(c.REPETICOES):
            tf.keras.backend.clear_session()
            fixar_semente(s)
            topo = construir_topo(Xt.shape[1], **cfg)
            topo.fit(Xt, yt, epochs=c.EPOCAS_PESQUISA, batch_size=lote, verbose=0)
            linhas.append({"parametro": nome, "valor": valor, "semente": s,
                           **metricas(yv, topo.predict(Xv, verbose=0))})
    print("sensibilidade:", nome)
sens = pd.DataFrame(linhas)
guardar_folha("5_sensibilidade", sens)

fig, eixos = plt.subplots(2, 3, figsize=(12, 6))
for ax, (nome, g) in zip(eixos.flat, sens.groupby("parametro", sort=False)):
    m = g.groupby("valor", sort=False)["f1_macro"].agg(["mean", "std"])
    ax.errorbar([str(v) for v in m.index], m["mean"], m["std"], marker="o", capsize=4)
    ax.set_title(nome)
    ax.grid(alpha=0.3)
fig.suptitle("Sensibilidade do F1 macro (validação), um parâmetro de cada vez")
fig.tight_layout()
fig.savefig(os.path.join(c.RESULTADOS, "5_sensibilidade.png"), dpi=150)

plt.figure(figsize=(7, 4))
for nome, g in h.groupby("metodo"):
    curva = g.groupby("avaliacao")["melhor_custo"].mean()
    plt.plot(curva.index, 1 - curva, label=nome)
plt.xlabel("n.º de treinos gastos")
plt.ylabel("melhor F1 macro até ao momento")
plt.title("Convergência com orçamento igual (média das sementes)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(c.RESULTADOS, "5_convergencia.png"), dpi=150)