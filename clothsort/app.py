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
        return None, None, None, None, None 
    return prever.carregar()


modelo, classes, lado, R, limiar_dist = obter_modelo()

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
    prob, dist, estranha = prever.classificar(modelo, classes, lado, R, limiar_dist, imagem)
    ms = 1000 * (time.time() - inicio)

    ordem = sorted(prob, key=prob.get, reverse=True)
    esq, dir_ = st.columns(2)
    esq.image(img_prep, caption=f.name)
    if estranha or prob[ordem[0]] < LIMIAR:
        dir_.metric("Classe prevista", "Peça não reconhecida")
        dir_.warning("Esta imagem não se parece com nenhuma peça que o modelo conhece.")
    else:
        dir_.metric("Classe prevista", NOMES.get(ordem[0], ordem[0]))
        dir_.write(f"Confiança: **{prob[ordem[0]]:.1%}** · {ms:.0f} ms")
    for k in ordem:
        dir_.progress(float(prob[k]), text=f"{NOMES.get(k, k)}: {prob[k]:.1%}")
    st.divider()

    registo = {
        "imagem": f.name,
        "classe": "Não reconhecida" if (estranha or prob[ordem[0]] < LIMIAR)
                 else NOMES.get(ordem[0], ordem[0]),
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
