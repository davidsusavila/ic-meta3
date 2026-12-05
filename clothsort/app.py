# app.py - aplicacao web ClothSort (correr com: streamlit run app.py)
import os
import time

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

import prever

NOMES = {
    "Tshirts": "T-shirt",
    "Shirts": "Camisa",
    "Jeans": "Calças de ganga",
    "Casual Shoes": "Calçado casual",
    "Socks": "Meias",
}
LIMIAR = 0.60  # abaixo disto a aplicacao avisa que tem duvidas

st.set_page_config(page_title="ClothSort", page_icon="👕")


@st.cache_resource(show_spinner="A carregar o modelo...")
def obter_modelo():
    caminho_modelo = os.path.join(prever.PASTA, "clothsort.keras")
    caminho_classes = os.path.join(prever.PASTA, "classes.json")
    if not (os.path.exists(caminho_modelo) and os.path.exists(caminho_classes)):
        return None, None, None
    return prever.carregar()


modelo, classes, lado = obter_modelo()

if "historico" not in st.session_state:
    st.session_state.historico = []

st.title("ClothSort")
if classes:
    st.write(
        "Classificação automática de roupa para doação. Reconhece: "
        + ", ".join(NOMES.get(x, x) for x in classes)
        + "."
    )
else:
    st.write("Classificação automática de roupa para doação.")
    st.warning(
        "Ainda não foram encontrados `modelo/clothsort.keras` e `modelo/classes.json`. "
        "Assim que o Passo 6 terminar e esses ficheiros forem colocados na pasta `modelo/`, "
        "reinicia a app para ativar as previsões reais."
    )

modo = st.radio("Origem da imagem", ["Ficheiro", "Câmara"], horizontal=True)
if modo == "Ficheiro":
    ficheiros = st.file_uploader(
        "Escolhe uma ou várias imagens",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )
else:
    foto = st.camera_input("Tira uma fotografia à peça, de preferência com fundo claro")
    ficheiros = [foto] if foto else []

for f in ficheiros:
    try:
        imagem = Image.open(f)
    except (UnidentifiedImageError, OSError):
        st.error(f"Não foi possível ler {f.name}. Experimenta outra imagem.")
        continue

    lado_vis = lado if lado else 224
    img_prep = prever.preparar(imagem, lado_vis)

    if modelo is None:
        esq, dir_ = st.columns(2)
        esq.image(img_prep, caption=f.name)
        dir_.info("Imagem carregada e preparada. A aguardar o ficheiro `modelo/clothsort.keras` (Passo 6).")
        st.divider()
        continue

    inicio = time.time()
    prob = prever.classificar(modelo, classes, lado, imagem)
    ms = 1000 * (time.time() - inicio)

    ordem = sorted(prob, key=prob.get, reverse=True)
    esq, dir_ = st.columns(2)
    esq.image(img_prep, caption=f.name)
    dir_.metric("Classe prevista", NOMES.get(ordem[0], ordem[0]))
    dir_.write(f"Confiança: **{prob[ordem[0]]:.1%}** · {ms:.0f} ms")
    if prob[ordem[0]] < LIMIAR:
        dir_.warning(
            "Confiança baixa: a peça pode não pertencer a nenhuma das classes conhecidas."
        )
    for k in ordem:
        dir_.progress(float(prob[k]), text=f"{NOMES.get(k, k)}: {prob[k]:.1%}")
    st.divider()

    registo = {
        "imagem": f.name,
        "classe": NOMES.get(ordem[0], ordem[0]),
        "confiança": f"{prob[ordem[0]]:.1%}",
    }
    if registo not in st.session_state.historico:
        st.session_state.historico.append(registo)

if st.session_state.historico:
    st.subheader("Imagens testadas nesta sessão")
    st.dataframe(pd.DataFrame(st.session_state.historico), hide_index=True)
    if st.button("Limpar histórico"):
        st.session_state.historico = []
        st.rerun()

st.caption(
    "O modelo foi treinado com fotografias de catálogo (fundo branco). "
    "Em fotografias do dia a dia pode errar mais. As imagens não são guardadas."
)
```[cite: 2, 15]

---

### 2. Correr localmente e validar (Passos 8.4 e 8.5)

Com o ambiente `ic-meta3` ativo, abre o terminal na pasta `clothsort` (ou executa pelo prompt do Conda) e corre[cite: 2]:

```bash
conda run -n ic-meta3 --no-capture-output streamlit run app.py
```[cite: 2]

* **Agora (antes do Passo 6):** já consegues abrir `http://localhost:8501`, testar o `file_uploader` / `camera_input`, ver o pré-processamento da imagem e confirmar o tratamento de ficheiros inválidos[cite: 2].
* **Assim que o teu colega concluir o Passo 6:** pede-lhe os ficheiros `modelo/clothsort.keras` e `modelo/classes.json` (e umas fotos de teste) e coloca-os dentro de `clothsort/modelo/`. Depois faz os testes do Passo 8.5[cite: 2]:
  * Testar `prever.py` na consola com uma imagem[cite: 2]:
```bash
conda run -n ic-meta3 python prever.py "caminho\da\imagem.jpg"