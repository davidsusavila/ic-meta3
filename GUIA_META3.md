# Guia da Meta 3: ClothSort (Transfer Learning e Deployment)

**Entrega:** 6 de dezembro de 2026, 20h00, no Moodle. **Defesa:** 7 e 11 de dezembro. **Cotação:** 5 valores.

Como usar: segue os passos por ordem. Em cada um lês a *Teoria*, escreves o código, lês *Como funciona*, corres, comparas com *O que deves ver* e respondes às perguntas de *Controlo* sem olhar para o guia. Só depois assinalas a caixa `[ ]`.

> **O que foi e não foi testado.** A pedido teu, parei os testes. O Passo 1 correu por inteiro com o teu ZIP (2 min 30 s) e todos os ficheiros passaram na verificação de sintaxe. Os **Passos 2 a 9 nunca foram executados com dados**: podem ter erros, e os tempos indicados são estimativas. Se algo falhar, envia-me a mensagem de erro completa. Uma primeira versão do Passo 2 esgotou a RAM do teu PC; a versão deste guia trabalha em blocos de 256 imagens para o evitar, mas fecha os programas pesados na mesma. Depois da tua pergunta de 2/12, o guia passou a usar **só técnicas lecionadas**. O Passo 1 foi alterado depois de ter corrido, por isso os valores da tabela desse passo vão variar ligeiramente.

## Índice

- [Parte A. O que falhou nas metas 1 e 2](#parte-a-o-que-falhou-nas-metas-1-e-2)
- [Parte B. O que a meta 3 pede](#parte-b-o-que-a-meta-3-pede)
- [Parte C. Teoria necessária](#parte-c-teoria-necessária)
- [Parte D. Plano de 8 dias](#parte-d-plano-de-8-dias)
- [Parte E. Implementação (Passos 0 a 9)](#parte-e-implementação)
- [Parte F. Relatório](#parte-f-relatório)
- [Parte G. Anexo de IA generativa](#parte-g-anexo-de-ia-generativa)
- [Parte H. Entrega](#parte-h-entrega)
- [Parte I. Preparação da defesa](#parte-i-preparação-da-defesa)

---

## Parte A. O que falhou nas metas 1 e 2

Não vi a grelha de correção nem os comentários do docente. O que se segue resulta de comparar o que entregaram com os enunciados; a importância relativa de cada ponto é a minha avaliação.

### Meta 1 (2 valores)

| # | O que foi feito | O que era pedido | Gravidade |
|---|---|---|---|
| 1 | Só uma MLP | O enunciado aceitava MLP **ou** CNN "de acordo com a natureza do problema". Mas o programa da UC (slide 15) pede "um primeiro modelo CNN". O `flatten()` destrói a estrutura espacial, e o relatório não justifica a escolha | Alta |
| 2 | Uma única configuração, (100, 50) | "Deverão ser analisadas e avaliadas **diferentes soluções**" com análise comparativa | Alta |
| 3 | Faltam **AUC** e **especificidade** | Estavam na lista obrigatória de métricas. `roc_auc_score` foi importado e nunca usado | Alta |
| 4 | 2000 imagens, com o relatório a invocar 14 424 | Mínimo de 10 000 amostras. Usaram 14% do que anunciaram | Alta |
| 5 | `.head(400)` | Fica com as *primeiras* 400 do CSV, não com uma amostra aleatória | Média |
| 6 | Só treino/teste | Sem validação, não há onde escolher parâmetros sem tocar no teste | Média |
| 7 | Sem estado da arte, benchmark nem referências | Perguntas explícitas do enunciado e uma secção obrigatória | Média |
| 8 | "Sucesso absoluto" | Shirts tem recall 0,76: falha quase 1 em cada 4 camisas. A afirmação "F1 > 0,98 e 0,96" está errada, porque os valores *são* 0,98 e 0,96 | Média |
| 9 | Duplicados não verificados | Encontrei **508 imagens exatamente iguais** (já a 224x224) entre as 14 419 destas 5 classes. Numa divisão aleatória, a mesma imagem pode cair no treino e no teste | Média |
| 10 | `except: pass`, caminho fixo `C:\Users\david\...`, ficheiro `.py.txt` | Erros escondidos e código que o docente não consegue correr | Baixa |

### Meta 2 (3 valores)

| # | Problema | Porque é grave |
|---|---|---|
| 1 | Continuou a ser uma MLP | A conclusão da meta 1 prometia "a transição para Redes Neuronais Convolucionais". Não foi cumprida |
| 2 | `lr = 0.0001 + (abs(raw) % 0.01)` | O resto da divisão transforma a taxa de aprendizagem numa serra: 37,009 dá 0,0091 e 37,011 dá 0,0011. Posições vizinhas têm valores sem relação, e o PSO só funciona se **estar perto significar parecido**. Na prática, a pesquisa do lr foi quase aleatória |
| 3 | Limites errados | O relatório diz neurónios em [16, 250]; o código pesquisou **[32, 200]**, porque foi isso que passaram ao `pso` e ao `aba` |
| 4 | Pesquisa só com 1 camada oculta, referência com 2 | A referência (100, 50) não existia no espaço de pesquisa |
| 5 | 34 avaliações contra 74 | O enunciado exige "recursos computacionais equivalentes". O relatório refere a diferença mas não a corrige |
| 6 | Sem sementes nem repetições | O PSO é estocástico. Uma execução não prova nada (a Lab 06 pede 10) |
| 7 | "Perde por apenas 1%" | 1% de 400 imagens são **4 imagens**. Sem repetições com outras sementes não se sabe se a diferença é real ou sorte, e as três accuracies (89,5; 88,5; 88,0) são demasiado próximas para tirar conclusões |
| 8 | O PSO da SwarmPackagePy tem defeitos | Ver a caixa abaixo |
| 9 | Sem gráficos de convergência, sensibilidade ou matriz de confusão; 6 páginas em 10 | Falta de análise experimental |
| 10 | **Sem relatório anexo de IA generativa** | Era obrigatório. Na meta 3 volta a ser |
| 11 | Datas dentro do ZIP: código de 8/11 às 22:53 e PDF de 9/11 às 18:00 | O prazo era 8/11 às 20h00. Confirma se entregaram fora de prazo; se sim, isso pode ter pesado na nota |

> **Defeitos do `pso` da SwarmPackagePy** (li o código-fonte instalado):
> 1. `Pbest` é **uma** posição, a melhor partícula da iteração atual. No PSO das aulas cada partícula tem o *seu* pbest.
> 2. `Pbest = self.__agents[i]` é uma *vista* do array, não uma cópia. A linha seguinte, `self.__agents += velocity`, altera o array no próprio sítio, por isso **o Gbest guardado também se move** e perde-se o melhor ponto.
>
> Testei-o com uma função quadrática simples, com 4 partículas e 5 iterações (os vossos valores): em **85 de 200 execuções** o Gbest devolvido era *pior* do que um ponto já avaliado. Com o `aba` aconteceu 0 vezes em 200. É um excelente argumento para a defesa.

### O que muda na meta 3

| Falha | Correção | Passo |
|---|---|---|
| MLP sem CNN | Transfer learning com uma CNN, comparado com uma CNN de raiz e com a MLP, nos **mesmos** dados | 2, 3, 7 |
| Poucos dados, `.head()` | Todas as 14 424 imagens; amostras aleatórias com semente | 1 |
| Fuga de informação | Duplicados removidos e divisão por grupo de produto | 1 |
| Métricas em falta | Todas, incluindo especificidade e AUC | 7 |
| Codificação do lr | Escala logarítmica contínua em [0, 1] | 5 |
| Orçamentos diferentes | Exatamente o mesmo limite de treinos, imposto por código | 5 |
| Sem repetições | 3 sementes, média ± desvio-padrão | 4, 5 |
| Sem anexo de IA | Modelo na Parte G | - |

---

## Parte B. O que a meta 3 pede

Cada exigência do enunciado e onde fica resolvida. Usa isto como lista final de verificação.

- [ ] Distribuição das classes e qualidade das imagens → Passo 1
- [ ] Balanceamento do treino (under/oversampling) → Passo 4
- [ ] Treino/validação/teste com teste independente → Passo 1
- [ ] Experiências com 25%, 50%, 75% e 100% do treino → Passo 4
- [ ] Escolher a arquitetura pelo compromisso precisão/parâmetros/tempo/latência → Passo 2
- [ ] Rede densa de topo → Passos 5 e 6. O fine-tuning é pedido "se aplicável": não o fazemos e justificamos no relatório (ver C.3)
- [ ] Otimizar **apenas** o topo; Swarm vs. Grid/Random → Passo 5
- [ ] Tudo em Excel e gráficos de sensibilidade → Passo 5
- [ ] Teste final: matriz de confusão, accuracy, precision, recall, F1 → Passo 7
- [ ] Modelo e mapa de classes guardados → Passo 6
- [ ] Web app pública: ficheiro ou câmara, mostra a imagem, classe, probabilidades, várias imagens seguidas → Passos 8 e 9
- [ ] Relatório com 6 capítulos (máx. 15 páginas) → Parte F
- [ ] Anexo de IA generativa com prompts, respostas e link público → Parte G

A nota "terá por base a **apresentação e defesa**". Saber explicar vale mais do que ter 0,5% a mais de accuracy.

---

## Parte C. Teoria necessária

### C.1 Porque é que a MLP era má escolha
Uma imagem 32x32x3 achatada dá 3072 entradas. A MLP (100, 50) tem 3072·100+100 + 100·50+50 + 50·5+5 = **312 605** pesos, e para ela o píxel (0,0) e o seu vizinho (0,1) são tão diferentes como dois píxeis de cantos opostos. Se a T-shirt se deslocar 3 píxeis, todas as entradas mudam. (Lab 05, secção 3.2: a camada Flatten elimina a estrutura espacial.)

### C.2 Redes convolucionais (slides 07; Lab 05, secção 4)
- **Convolução:** um filtro pequeno (3x3) desliza pela imagem. Em cada posição multiplica os píxeis pelos seus pesos e soma. Resultado: um *feature map* que indica *onde* aparece o padrão. **Os mesmos pesos** servem para toda a imagem.
- **Parâmetros** de uma camada: (altura·largura·canais de entrada + 1)·filtros. Exemplo: 32 filtros 3x3 sobre RGB dá (3·3·3+1)·32 = **896**.
- **ReLU:** max(0, z). Rápida; introduz não-linearidade.
- **Pooling:** resume uma zona pelo máximo ou pela média. Não tem pesos e reduz a dimensão.
- **Hierarquia:** as primeiras camadas detetam linhas e cores; as do meio, texturas e formas; as últimas, objetos.
- **Softmax:** transforma as 5 saídas em probabilidades que somam 1.
- **Entropia cruzada:** custo = -log(probabilidade dada à classe certa). Prever 0,9 custa 0,11; prever 0,01 custa 4,6. Castiga muito os erros confiantes.

### C.3 Transfer learning (slides 07, "Transferência com CNN")
A MobileNetV2 foi treinada com cerca de um milhão de imagens da ImageNet. As primeiras camadas (linhas, texturas, formas) servem para qualquer imagem. Por isso:

1. `include_top=False`: deitamos fora o classificador das 1000 classes.
2. `trainable=False`: congelamos a base. É um **extrator de características**.
3. Acrescentamos um **topo** (rede densa) com as nossas 5 classes e treinamos só esse.
4. **Fine-tuning** (Lab 05, 4.2): descongelar algumas camadas da base e voltar a treinar. O enunciado pede-o só "se aplicável". **Não o fazemos**, e a justificação para o relatório é esta: (a) a base congelada permite guardar as features e fazer centenas de treinos no Passo 5 (ver C.5); (b) com cerca de 1765 imagens de treino, ajustar milhões de pesos arrisca overfitting; (c) a MobileNetV2 tem detalhes (camadas de normalização por lote) que exigem cuidados fora da matéria. Fica como trabalho futuro.

É o que fizeram no Orange (Lab 05, secção 5): *Image Embedding* (CNN congelada) + *Logistic Regression* (topo).

**A MobileNetV2** usa *depthwise separable convolutions*: separa a convolução normal em (a) um filtro por canal e (b) uma convolução 1x1 que mistura os canais. Custa cerca de 8 a 9 vezes menos para filtros 3x3. Tem ainda *inverted residuals*: expande os canais, filtra, comprime, e soma a entrada à saída (skip connection). A Lab 05 recomenda-a por ser leve.

### C.4 Porquê AveragePooling2D antes do Flatten
A base devolve 7x7x1280: 1280 mapas de 7x7. Nos slides 07 (VGG16) a base é seguida diretamente de `Flatten`, o que aqui daria 62 720 entradas; ligá-las a 128 neurónios custaria **8,0 milhões** de pesos. Por isso pomos antes um `AveragePooling2D(pool_size=(7, 7))`, a camada de pooling por média que usaram na LeNet-5 (Lab 05). Com uma janela de 7x7, cada mapa fica reduzido à sua média, a saída é 1x1x1280 e o `Flatten` transforma-a num vetor de 1280 entradas: **164 mil** pesos no topo. Menos pesos, menos overfitting.

### C.5 Features em cache: a ideia que torna tudo rápido
Se a base está congelada, a mesma imagem dá **sempre** o mesmo vetor de 1280 números. Calculamo-lo uma vez (Passo 2) e guardamo-lo. Daí em diante, treinar o topo é treinar uma rede pequena sobre uma tabela: segundos em vez de minutos. É isto que permite centenas de treinos no Passo 5. O preço: com cache não se pode fazer data augmentation nem fine-tuning, porque a imagem já não passa pela base. É uma das razões para não fazermos fine-tuning (C.3).

### C.6 Treino, validação e teste
| Conjunto | Serve para | Analogia |
|---|---|---|
| Treino (60%) | Ajustar os **pesos** | Estudar a matéria |
| Validação (20%) | Escolher **híper-parâmetros**, épocas, arquitetura | Fazer exames de anos anteriores |
| Teste (20%) | Medir **uma vez**, no fim | O exame |

Se usares o teste para escolher seja o que for, deixa de ser independente: é *data leakage* (slides 04). Cuidado extra aqui: o mesmo produto aparece várias vezes no catálogo. Se uma foto ficar no treino e a "irmã" no teste, a nota sai inflacionada. Os slides 04 resolvem isto com **GroupKFold**; nós usamos a versão estratificada.

### C.7 Regularização (slides 02 e 07)
- **Dropout:** em cada passo do treino desliga ao acaso uma fração dos neurónios; na previsão estão todos ligados.
- **L2:** soma ao custo λ·Σw², o que empurra os pesos para valores pequenos.
- **Overfitting:** treino muito melhor do que validação. **Underfitting:** ambos maus.

### C.8 Métricas (slides 04; Lab 01)
Para uma classe k contra as outras:

| Métrica | Fórmula | Pergunta |
|---|---|---|
| Precision | TP/(TP+FP) | Das que disse serem k, quantas eram? |
| Recall | TP/(TP+FN) | Das que eram k, quantas apanhei? |
| Especificidade | TN/(TN+FP) | Das que não eram k, quantas rejeitei bem? |
| F1 | 2·P·R/(P+R) | Equilíbrio entre as duas |
| AUC | área sob a curva ROC | Um exemplo de k tem pontuação mais alta do que um de fora? |

**Macro** = média simples das 5 classes. No nosso teste há 1374 T-shirts e só 117 Jeans: um modelo que acertasse só nas T-shirts já teria accuracy de 49%. Por isso otimizamos o **F1 macro**, onde cada classe pesa o mesmo.

### C.9 PSO (slides 08; Lab 06)
Cada partícula é um ponto do espaço de híper-parâmetros:

```
v = w·v  +  c1·r1·(pbest - x)  +  c2·r2·(gbest - x)
     |           |                     |
  inércia   experiência própria   experiência do enxame
x = x + v
```

`w` alto explora, `w` baixo intensifica. `r1`, `r2` são aleatórios em [0,1]. `vmax` limita o passo. Variáveis discretas (unidades, lote): move-se em contínuo e converte-se ao avaliar (slide 54).

### C.10 De onde vem cada técnica

Tudo o que é conceito de IC no guia está nos materiais da UC:

| Técnica | Onde foi dada |
|---|---|
| Keras `Sequential`, `Input`, `Dense`, `Dropout`, `Flatten`, `Conv2D`, `MaxPooling2D`, `AveragePooling2D`, ReLU, softmax, Adam, `sparse_categorical_crossentropy` | Slides 07; Lab 05 (MNIST, LeNet-5) |
| Normalizar píxeis dividindo por 255 | Lab 05 (MNIST); Ficha 03 |
| Transfer learning: `include_top=False`, `trainable=False`, `preprocess_input`, pesos ImageNet, MobileNetV2, ResNet | Slides 07 (VGG16); Lab 05, 4.2 |
| EfficientNet; balanceamento por under/oversampling; Grid/Random Search; Excel; Streamlit | Enunciado da meta 3 |
| Regressão logística; `StandardScaler`; `Pipeline` | Slides 02, 04, 06; Orange na Lab 05 |
| `MLPClassifier`; `train_test_split(stratify=...)`; `random_state` | Ficha 03 |
| Treino/validação/teste; `GroupKFold`; duplicados como problema de qualidade | Slides 04; Lab 02 |
| Matriz de confusão, precision, recall, F1, macro, ROC/AUC | Slides 04 |
| Especificidade | Lab 01; enunciado da meta 1 |
| L2 e dropout (regularização) | Slides 02 e 07 |
| Escolher épocas pelo `history` (overfitting quando o treino se afasta da validação) | Slides 07 |
| PSO global best, pbest/gbest, w, c1, c2, Vmax, variáveis discretas arredondadas | Slides 08 (31, 54 a 59); Lab 06 |
| Repetir com sementes e reportar média ± desvio-padrão | Lab 06 |
| SwarmPackagePy (ABA) | Enunciados das metas 2 e 3 |
| Persistência (`.keras`, `joblib`) | Slides 07 |

O resto é infraestrutura em Python e não conceito de IC: ler o ZIP (`zipfile`), detetar duplicados exatos (`hashlib`), abrir imagens (PIL, que já usavam nas metas 1 e 2), rodar fotos de telemóvel (`exif_transpose`), libertar memória (`clear_session`), e a memória da página e a cache do modelo no Streamlit (`session_state`, `cache_resource`). Se o docente perguntar, apresenta-os assim.

---

## Parte D. Plano de 8 dias

| Dia | Trabalho |
|---|---|
| Sáb 28/11 | Partes A a C; Passos 0 e 1 |
| Dom 29/11 | Passos 2 e 3 |
| Seg 30/11 | Passo 4; começar a escrever os cap. 1 e 2 |
| Ter 01/12 | Passo 5 (deixar a correr; ler sobre PSO e ABA enquanto corre) |
| Qua 02/12 | Passo 6; tirar fotografias reais |
| Qui 03/12 | Passos 7 e 8 |
| Sex 04/12 | Passo 9 (publicar). **Não deixar para o fim:** é o que mais depende de terceiros |
| Sáb 05/12 | Relatório completo e anexo de IA |
| Dom 06/12 | Rever, gerar ZIP, entregar **antes das 18h00** |

---

## Parte E. Implementação

### Passo 0. Preparar o ambiente

- [ ] **0.1** O ambiente conda `ic-meta3` já está criado no teu PC (Python 3.12, TensorFlow CPU 2.21, Keras 3.15.1, scikit-learn 1.9.1, SwarmPackagePy 1.0.0a5, Streamlit 1.67). No PC do David cria-se assim, um comando de cada vez:

```bash
conda create -y -n ic-meta3 -c conda-forge python=3.12 pip
```
```bash
conda activate ic-meta3
```
```bash
pip install tensorflow-cpu==2.21.0 keras==3.15.1 scikit-learn==1.9.1 pandas==3.1.1 matplotlib pillow openpyxl streamlit==1.67.0 "spyder-kernels==3.1.*" setuptools wheel
```
```bash
pip install --no-build-isolation SwarmPackagePy
```
  O `--no-build-isolation` é necessário porque o instalador da SwarmPackagePy precisa do numpy já presente; sem ele falha com *No module named 'numpy'* (aconteceu-me). No Windows, se `tensorflow-cpu` não instalar, usa `tensorflow==2.21.0`.

- [ ] **0.2** Ligar o Spyder: *Tools → Preferences → Python interpreter → Use the following interpreter* → `/home/furet/anaconda3/envs/ic-meta3/bin/python`. Depois reinicia a consola. O `spyder-env` continua a ser só o editor.
- [ ] **0.3** Testa na consola: `import tensorflow as tf; print(tf.__version__)`.
- [ ] **0.4** Cria a pasta `clothsort` dentro de `meta3_2023138741_2023153180`. Todos os ficheiros `.py` ficam lá. No Spyder, define-a como *working directory*.
- [ ] **0.5** **Não extraias o `archive.zip`** (24,8 GB). O Passo 1 lê diretamente de dentro dele.

Estrutura final:

```
clothsort/
  config.py  registo.py  modelo.py        <- partilhados
  passo1_dados.py ... passo7_teste.py     <- correr por ordem
  prever.py  app.py  requirements.txt     <- aplicacao web
  dados/  resultados/  modelo/            <- criadas automaticamente
  fotos_reais/<classe>/*.jpg              <- tiradas por voces
```

Nota do Spyder: sempre que alterares `config.py` ou `modelo.py`, reinicia a consola (*Consoles → Restart kernel*), porque o Python não volta a ler módulos já importados.

#### 0.6 `config.py`

- [ ] Escreve este ficheiro:

```python
# config.py - todas as decisoes do projeto num unico sitio
import os

# --- caminhos ---------------------------------------------------------------
ZIP_KAGGLE = os.path.expanduser("~/Downloads/archive.zip")   # <- muda se preciso
PASTA = os.path.dirname(os.path.abspath(__file__))           # pasta deste ficheiro
DADOS = os.path.join(PASTA, "dados")                         # imagens 224x224 e CSV
IMAGENS = os.path.join(DADOS, "imagens")
RESULTADOS = os.path.join(PASTA, "resultados")               # graficos e Excel
MODELO = os.path.join(PASTA, "modelo")                       # modelo final + classes
EXCEL = os.path.join(RESULTADOS, "resultados_meta3.xlsx")

for pasta in (DADOS, IMAGENS, RESULTADOS, MODELO):
    os.makedirs(pasta, exist_ok=True)

# --- problema ---------------------------------------------------------------
# valores da coluna articleType; a ordem da lista define o numero da classe
CLASSES = ["Tshirts", "Shirts", "Jeans", "Casual Shoes", "Socks"]
LADO = 224                 # MobileNetV2 foi pre-treinada com 224x224
SEMENTE = 42               # reprodutibilidade

# --- orcamento da otimizacao ------------------------------------------------
ORCAMENTO = 36             # treinos por metodo (igual para todos!)
EPOCAS_PESQUISA = 10       # epocas de cada treino durante a pesquisa
REPETICOES = 3             # sementes diferentes nos metodos estocasticos
```

**Como funciona.** Todas as decisões estão num único sítio: se o docente perguntar "e com outra semente?", mudas um número. `expanduser("~")` converte `~` na tua pasta pessoal. O David muda `ZIP_KAGGLE` para o caminho dele, por exemplo `r"D:\archive.zip"`. `os.path.dirname(os.path.abspath(__file__))` é a pasta do próprio ficheiro, por isso nada depende do PC.

**Porquê as mesmas 5 classes?** O enunciado manda usar "o dataset utilizado nas fases anteriores". Mantê-las permite comparar com a MLP. Acrescentar classes é só mudar a lista (e repetir tudo desde o Passo 1), mas faz isso apenas se sobrar tempo.

#### 0.7 `registo.py`

- [ ] Escreve este ficheiro:

```python
# registo.py - escreve tabelas no Excel, uma folha por experiencia
import os
import pandas as pd
import config as c

def guardar_folha(nome, tabela):
    """Guarda um DataFrame numa folha; se a folha ja existir, e substituida."""
    if os.path.exists(c.EXCEL):
        escritor = pd.ExcelWriter(c.EXCEL, engine="openpyxl", mode="a",
                                  if_sheet_exists="replace")
    else:
        escritor = pd.ExcelWriter(c.EXCEL, engine="openpyxl")
    with escritor:
        tabela.to_excel(escritor, sheet_name=nome, index=False)
    print(f"[Excel] folha '{nome}' com {len(tabela)} linhas")
```

**Como funciona.** Um `.xlsx` é um livro com folhas. Se o livro já existe, abre em modo `"a"` (acrescentar) e substitui só a folha com o mesmo nome. O `with` garante que o ficheiro é fechado. **Fecha o Excel/LibreOffice antes de correr**, senão a escrita pode falhar.

#### 0.8 `modelo.py`

- [ ] Escreve este ficheiro:

```python
# modelo.py - funcoes partilhadas: ler dados, balancear, construir e avaliar redes
import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from tensorflow.keras import Sequential, layers, regularizers
from tensorflow.keras.applications import MobileNetV2

import config as c


def fixar_semente(s):
    """Torna as experiencias repetiveis (pesos iniciais, baralhamento, dropout)."""
    random.seed(s)
    np.random.seed(s)
    tf.random.set_seed(s)


# ---------------------------------------------------------------- dados
def ler_divisao():
    d = pd.read_csv(os.path.join(c.DADOS, "divisao.csv"))
    d["y"] = d["classe"].map({nome: i for i, nome in enumerate(c.CLASSES)})
    return d


def ler_imagens(ids, lado=c.LADO):
    """Devolve um array (n, lado, lado, 3) de inteiros 0-255."""
    X = np.empty((len(ids), lado, lado, 3), dtype=np.uint8)
    for i, n in enumerate(ids):
        img = Image.open(os.path.join(c.IMAGENS, f"{n}.jpg")).convert("RGB")
        if lado != c.LADO:
            img = img.resize((lado, lado))
        X[i] = np.asarray(img)
    return X


def ler_features():
    """Features da base pre-treinada (gravadas no passo 2)."""
    f = np.load(os.path.join(c.DADOS, "features.npz"))
    X, y, conjunto = f["X"], f["y"], f["conjunto"]
    return {k: (X[conjunto == k], y[conjunto == k])
            for k in ("treino", "validacao", "teste")}


def indices_balanceados(y, metodo="under", semente=c.SEMENTE):
    """Indices de TREINO balanceados.
    under: todas as classes ficam com o tamanho da mais pequena (sem repeticao)
    over : todas ficam com o tamanho da maior (repetindo exemplos)
    """
    rng = np.random.default_rng(semente)
    contagens = np.bincount(y)
    alvo = contagens.min() if metodo == "under" else contagens.max()
    escolhidos = []
    for classe in range(len(contagens)):
        idx = np.flatnonzero(y == classe)
        if metodo == "under":
            escolhidos.append(rng.choice(idx, alvo, replace=False))
        else:
            extra = rng.choice(idx, alvo - len(idx), replace=True)
            escolhidos.append(np.concatenate([idx, extra]))
    escolhidos = np.concatenate(escolhidos)
    rng.shuffle(escolhidos)
    return escolhidos


# ---------------------------------------------------------------- redes
def construir_extrator(Rede=MobileNetV2):
    """Rede pre-treinada sem o classificador original, congelada.
    A base devolve 7x7x1280 (MobileNetV2); o AveragePooling2D 7x7 faz a media de
    cada mapa e o Flatten transforma o resultado num vetor de 1280 features."""
    base = Rede(weights="imagenet", include_top=False,
                input_shape=(c.LADO, c.LADO, 3))
    base.trainable = False
    return Sequential([layers.Input((c.LADO, c.LADO, 3)), base,
                       layers.AveragePooling2D(pool_size=(7, 7)),
                       layers.Flatten()], name="extrator")


def construir_topo(n_entradas, unidades=128, dropout=0.3, lr=1e-3,
                   ativacao="relu", l2=0.0):
    """Rede densa de classificacao (top layers)."""
    topo = Sequential([
        layers.Input((n_entradas,)),
        layers.Dense(unidades, activation=ativacao,
                     kernel_regularizer=regularizers.l2(l2)),
        layers.Dropout(dropout),
        layers.Dense(len(c.CLASSES), activation="softmax"),
    ], name="topo")
    topo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return topo


def extrair_features(rede, preprocessar, ids, bloco=256):
    """Passa as imagens por uma rede, em blocos (nunca todas na memoria ao mesmo
    tempo). Serve para extrair features e tambem para prever com o modelo final."""
    ids = list(ids)
    partes = []
    for i in range(0, len(ids), bloco):
        X = ler_imagens(ids[i:i + bloco]).astype("float32")
        partes.append(rede.predict(preprocessar(X), batch_size=32, verbose=0))
    return np.concatenate(partes)


# ---------------------------------------------------------------- avaliacao
def metricas(y, prob):
    """Accuracy e F1 macro (media simples do F1 das classes)."""
    pred = prob.argmax(axis=1)
    return {"accuracy": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro")}
```

**Como funciona, função a função:**

- `fixar_semente`: há três geradores de acaso (Python, numpy, TensorFlow). Fixar os três faz com que correr duas vezes dê resultados iguais ou muito próximos.
- `ler_divisao`: lê a tabela do Passo 1 e converte o nome da classe em número (Tshirts=0, ..., Socks=4), pela ordem de `CLASSES`.
- `ler_imagens`: cria um array `uint8` (1 byte por valor). Uma imagem 224x224x3 ocupa 150 KB; em `float32` ocuparia 602 KB. É essa diferença que esgotava a memória.
- `ler_features`: devolve um dicionário `{"treino": (X, y), ...}`.
- `indices_balanceados`: devolve **posições**, não dados. `np.bincount` conta exemplos por classe. *under*: sorteia em cada classe tantos quantos tem a mais pequena, sem repetir. *over*: mantém todos e repete ao acaso até igualar a maior.
- `extrair_features`: lê 256 imagens, pré-processa, passa na rede, guarda os 1280 números e avança. A memória nunca tem mais do que um bloco de imagens.
- `construir_extrator`: ver C.3 e C.4. Recebe a classe da rede (por omissão a MobileNetV2), para o Passo 2 poder comparar várias com o mesmo código. `layers.Input` indica o tamanho da entrada, como no exemplo do Optuna da Lab 06.
- `construir_topo`: `Dense(unidades) → Dropout → Dense(5, softmax)`. Com 128 unidades: 1280·128+128 + 128·5+5 = **164 613** pesos. `sparse_categorical_crossentropy` é a entropia cruzada para etiquetas inteiras (0 a 4), sem one-hot. `Adam` é o gradiente descendente com passo adaptado a cada peso.
- `metricas`: `argmax(axis=1)` escolhe a coluna com maior probabilidade.

**Controlo:** Porque é que `extrair_features` trabalha em blocos? O que acontece aos exemplos que sobram no undersampling?

---

### Passo 1. Dados: limpar, redimensionar e dividir

**Teoria:** C.6 e slides 01 ("Desafios: dados de má qualidade") e 04 (GroupKFold).

- [ ] Escreve `passo1_dados.py` e corre (cerca de 3 minutos):

```python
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
```

**Como funciona:**

1. **ZIP.** `zipfile.ZipFile` lê o índice; `z.read(nome)` descomprime só esse ficheiro. O ZIP da Kaggle traz tudo em duplicado (`fashion-dataset/...` e `fashion-dataset/fashion-dataset/...`); `min(..., key=len)` escolhe o caminho mais curto, e o dicionário `caminho` associa cada id à imagem dessa cópia.
2. **Filtro.** Igual às metas anteriores, mas **sem** o `.head(400)`.
3. **Redimensionar.** Todas as imagens passam a 224x224, o tamanho com que a MobileNetV2 foi treinada (a Lab 05 pede redimensionar para a entrada esperada pelo modelo). As fotos originais são 3:4, por isso ficam ligeiramente esticadas na horizontal. Como isso acontece igualmente no treino, no teste e na aplicação, a rede aprende com essa deformação. `img.draft` pede ao leitor de JPEG uma versão já reduzida (mais rápido).
4. **Qualidade.** Contamos ficheiros em falta, corrompidos e lisos (desvio-padrão dos píxeis < 5). O `except` **mostra** o erro, ao contrário do `except: pass` antigo.
5. **Duplicados.** O MD5 é uma "impressão digital": píxeis iguais dão o mesmo código. Iguais com classes diferentes: removem-se todas (não sabemos qual está certa). Iguais com a mesma classe: fica uma.
6. **Divisão.** `GroupKFold` (slides 04) com 5 partes dá 5 x 20%. A parte 0 é o teste, a 1 a validação, as outras 3 o treino. Todas as linhas com o mesmo nome de produto ficam na mesma parte; é o exemplo das fotografias da mesma pessoa dos slides. Ao contrário do `train_test_split(stratify=...)`, o `GroupKFold` não garante as mesmas proporções de classes, por isso o código imprime-as: com quase 14 000 imagens devem ficar muito próximas. Se uma classe se afastar mais de 2 pontos percentuais, experimenta outra `SEMENTE`.
7. **`assert`.** Se algum produto estiver em dois conjuntos, o programa para. É a prova de independência para o relatório.

**O que deves ver.** Os valores abaixo são reais, obtidos com o teu ZIP, mas com a versão anterior do passo (preenchimento com branco e divisão estratificada). Com a versão atual, a divisão e o número de duplicados vão mudar um pouco:

| classe | treino | validação | teste | total |
|---|---|---|---|---|
| Tshirts | 4120 | 1374 | 1374 | 6868 |
| Shirts | 1758 | 586 | 585 | 2929 |
| Jeans | 353 | 117 | 117 | 587 |
| Casual Shoes | 1706 | 569 | 569 | 2844 |
| Socks | 409 | 137 | 137 | 683 |

4 imagens sem ficheiro, 0 corrompidas, 1 lisa, 0 ambíguas, **508 duplicadas**. Total: 13 911 imagens. Usa no relatório os números que **tu** obtiveres.

**Para o relatório (cap. 1):** esta tabela, `1_distribuicao.png` e o desequilíbrio de 11,7 para 1 entre Tshirts e Jeans.

**Controlo:** Porque é que a validação e o teste **não** se balanceiam? (Devem refletir a realidade; para corrigir o desequilíbrio usamos métricas macro.)

---

### Passo 2. Escolher a arquitetura e extrair features

**Teoria:** C.3, C.4, C.5.

- [ ] Escreve `passo2_features.py` e corre. Descarrega os pesos da EfficientNetB0 e da ResNet50V2 na primeira vez (a MobileNetV2 já está em `~/.keras`). Estimativa: 5 a 20 minutos em CPU.

```python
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
```

**Como funciona:**

- Cada candidata tem a **sua** função de pré-processamento: a MobileNetV2 e a ResNet50V2 querem [-1, 1]; a EfficientNet recebe [0, 255] e normaliza por dentro. Trocá-las é um erro clássico que estraga tudo sem dar mensagem de erro.
- **Comparação justa:** mesmos dados, mesmo classificador simples (regressão logística, slides 02). O que varia é só a base.
- `make_pipeline(StandardScaler(), ...)`: a média e o desvio são calculados só no treino (slides 04: evitar leakage).
- **Latência:** mediana de 20 previsões de uma imagem, descartando a primeira.
- **Parte B:** guarda `features.npz` com todas as imagens das 3 partições. O teste também é extraído, mas a base não aprende nada com ele: nenhum peso é ajustado.

**Como decidir:** constrói no relatório a tabela F1 macro / parâmetros / latência. Se outra base ganhar por menos de ~1 ponto, a MobileNetV2 justifica-se por ser a mais pequena e rápida e por o alojamento gratuito ter pouca memória. Se outra ganhar claramente, é preciso trocar a rede em `construir_extrator` e a função `preprocess_input` em `prever.py`, no Passo 6 e no Passo 7; diz-me e ajudo.

**Controlo:** Se a base está congelada, porque é que cada imagem só precisa de passar por ela uma vez?

---

### Passo 3. Referências: MLP e CNN de raiz

**Teoria:** C.1 e C.2. Este passo responde diretamente à crítica das metas anteriores.

- [ ] Escreve `passo3_baselines.py` e corre:

```python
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
```

**Como funciona (a CNN, camada a camada):**

| Camada | Saída | Parâmetros |
|---|---|---|
| Input (já dividida por 255) | 64x64x3 | 0 |
| Conv2D 32 | 64x64x32 | (9·3+1)·32 = 896 |
| MaxPooling | 32x32x32 | 0 |
| Conv2D 64 | 32x32x64 | (9·32+1)·64 = 18 496 |
| MaxPooling | 16x16x64 | 0 |
| Conv2D 128 | 16x16x128 | (9·64+1)·128 = 73 856 |
| MaxPooling | 8x8x128 | 0 |
| Flatten, Dropout | 8192 | 0 |
| Dense 64 | 64 | 8192·64+64 = 524 352 |
| Dense 5 | 5 | 325 |
| **Total** | | **617 925** |

A parte convolucional tem só 93 mil pesos; o resto está na primeira camada densa. O número de filtros duplica depois de cada pooling, como recomendam os slides 07. A MLP treina com os **mesmos** 1765 exemplos e com a mesma configuração das metas 1 e 2.

**Atenção:** a MLP pode avisar que não convergiu em 50 iterações (`ConvergenceWarning`). Mantemos 50 para ser fiel à meta 1; refere-o no relatório. E a comparação não isola uma só causa: a CNN recebe 64x64 e a MLP 32x32. Diz isso antes que o docente o diga.

**Controlo:** Calcula à mão os 18 496 parâmetros da segunda convolução.

---

### Passo 4. Balanceamento e tamanho do treino

**Teoria:** slides 02 ("Complexidade vs. dimensão do conjunto de treino").

- [ ] Escreve `passo4_tamanho.py` e corre (estimativa: 5 a 15 minutos):

```python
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
```

**Como funciona:**

- **Três estratégias**, as que o enunciado nomeia: sem balancear (cerca de 8300 imagens); *undersampling* (5 x a classe mais pequena, cerca de 1765); *oversampling* (5 x a maior, cerca de 20 600, com repetições).
- **Só o treino é balanceado.** A validação fica igual para todas.
- `f1_pior_classe` mostra se alguma classe foi sacrificada; a média pode escondê-lo.
- **Tamanhos:** 5, 10, 25, 50, 75 e 100% do treino balanceado. Os quatro últimos são os pedidos; 5 e 10% ajudam a ver onde a curva cai. `stratify` mantém 1/5 por classe.
- **3 sementes** por ponto: a barra de erro mostra se uma diferença é real ou ruído.

**Como interpretar:** se a curva aplana (por exemplo, 50% quase igual a 100%), mais dados já não ajudam: é o benefício do transfer learning. Se a accuracy de treino for muito superior ao F1 de validação, há overfitting. Com poucos dados é normal o treino chegar a 100%.

**Decisão de balanceamento:** os passos seguintes usam *undersampling* porque é rápido e não repete exemplos. Se a tabela mostrar que outra estratégia ganha por mais do que os desvios-padrão, tens duas opções: justificar o undersampling pelo custo, ou trocar `"under"` nos Passos 5 e 6. Se trocares, muda nos dois.

**Controlo:** Porque é que o oversampling tem de ser feito **depois** da divisão?

---

### Passo 5. Otimização dos híper-parâmetros do topo

**Teoria:** C.9, slides 04 (Grid Search) e 08 (slides 54 a 59), Lab 06. É o passo que mais vale estudar.

- [ ] Escreve `passo5_otimizacao.py`. São cerca de 450 treinos curtos; estimativa de 20 a 60 minutos.
- [ ] **Ensaio primeiro:** põe temporariamente `ORCAMENTO = 4` e `REPETICOES = 1` em `config.py`, corre só para ver se chega ao fim, e repõe os valores.

```python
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
```

**Como funciona:**

**1. Codificação.** Os algoritmos movem-se num cubo [0, 1]^4; `descodificar` traduz:

| Dimensão | Híper-parâmetro | Exemplo: 0,5 significa |
|---|---|---|
| p[0] | unidades em {16, 32, 64, 128, 256} | 64 |
| p[1] | dropout em [0; 0,6] | 0,30 |
| p[2] | lr = 10^(-4+2p), de 1e-4 a 1e-2 | 1e-3 |
| p[3] | lote em {16, 32, 64, 128} | 64 |

O lr é **logarítmico** porque passar de 0,0001 para 0,001 importa tanto como de 0,001 para 0,01. A função é monótona: pontos próximos dão valores próximos. Compara com o `%` da meta 2.

**2. Função objetivo.** Segue os 4 pontos do enunciado da meta 2 (recebe, treina, mede na validação, devolve). Custo = 1 - F1 macro, porque os enxames **minimizam**. Três cuidados:
 - *Memória:* uma configuração repetida devolve o valor guardado e não gasta orçamento.
 - *Orçamento:* ao 37.º treino lança `OrcamentoEsgotado` e o método para. **Todos têm o mesmo limite**, que era a falha 5 da meta 2.
 - *Acaso:* todos os treinos partem da mesma semente, para que a diferença venha dos híper-parâmetros. Guardamos e repomos o estado do gerador, senão o PSO repetiria sempre os mesmos números "aleatórios".

**3. Os métodos.**
 - *Grid:* 3·2·3·2 = 36 combinações fixas. Simples, mas só testa 3 valores de lr.
 - *Random:* 36 pontos ao acaso. Testa 36 valores de lr diferentes.
 - *PSO:* escrito por nós a partir dos slides 57-58, com pbest por partícula e `.copy()` (o defeito da biblioteca). Acrescentámos `vmax`. 6 partículas.
 - *ABA:* da SwarmPackagePy. Com 6 abelhas, as 3 melhores ficam e cada uma gera uma vizinha: `nova = x + phi·(x - x_k)`, com phi em [-1, 1] e x_k outra abelha ao acaso. Com 10 ou menos abelhas não há exploradoras aleatórias, o que o torna sujeito a estagnar.

**4. Proteção.** Um enxame que convergiu propõe sempre o mesmo ponto; a memória responde e o orçamento nunca acabaria. Ao fim de 720 chamadas paramos. Por isso PSO e ABA **podem** fazer menos de 36 treinos: a coluna `treinos` do resumo mostra-o, e deves comentá-lo.

**5. Confirmação.** Com cerca de 360 tentativas, o melhor resultado é em parte sorte ("ganhou a lotaria da validação"). Repetimos as 5 melhores com outras 3 sementes e escolhemos pela **média**.

**6. Sensibilidade.** Parte-se da melhor configuração e varia-se **um** parâmetro de cada vez, incluindo valores extremos (lr 0,1; dropout 0,8) e ainda ativação e L2, que não entraram na pesquisa. Repara que 8 unidades e lote 8 ficam fora dos limites pesquisados: servem para ver se os limites foram bem escolhidos.

**Como interpretar:**
- É provável que os 4 métodos fiquem muito próximos. **Não é um fracasso:** com boas features o problema é fácil e a superfície é plana. O que conta é mostrá-lo com média ± desvio e dizer que as diferenças estão (ou não) dentro do ruído.
- Espera-se que o lr seja o mais sensível, com quebra nos extremos. Confirma nos teus gráficos; não escrevas isto sem ver.
- `f1_dp` da Grid é vazio: é determinista, só corre uma vez. E a sua curva não é uma "convergência": é só a ordem da grelha.

**Controlo:** O que mudaria no PSO se c1 = 0? E se c2 = 0? Porque é que o custo é 1 - F1 e não F1?

---

### Passo 6. Modelo final e persistência

**Teoria:** slides 07 ("Persistência" e o `history` do `fit`) e Lab 05, secção 4.2 (rede como extrator de características).

- [ ] Escreve `passo6_modelo_final.py` e corre (estimativa: 1 a 3 minutos):

```python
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
```

**Como funciona:**

- **A. Épocas.** Treinamos 40 épocas a vigiar a validação e escolhemos aquela em que `val_loss` é mínima. Depois disso a perda de validação costuma subir enquanto a de treino desce: é overfitting. Retreinamos do zero com esse número.
- **B.** Treino definitivo do topo e registo dos resultados na validação.
- **C. Modelo completo.** `Sequential([extrator, topo])`: o mesmo empilhamento do exemplo VGG16 dos slides 07 (`basemodel` seguido das camadas densas). O extrator é construído de novo com os pesos da ImageNet, que são exatamente os usados no Passo 2, e o topo é o que acabou de ser treinado. O modelo espera imagens já passadas por `preprocess_input` (de [0, 255] para [-1, 1]); é `prever.py` que o faz, como nos slides.
- **D. Persistência.** O `.keras` guarda arquitetura e pesos (slides 07, ligação "serialization and saving"). `classes.json` guarda a ordem das classes: sem ele, "saída 3" não diz nada. O `assert` prova que o modelo relido do disco, a partir de imagens, dá as mesmas probabilidades que o topo a partir das features guardadas.

**Controlo:** Porque se lê a configuração do Excel em vez de a copiar? Que dois ficheiros tem de levar a aplicação web, e porquê os dois?

---

### Passo 7. Avaliação final no teste

**Teoria:** C.8.

- [ ] **Antes:** tira 5 a 10 fotografias de roupa vossa por classe e põe-nas em `fotos_reais/Tshirts/`, `fotos_reais/Shirts/`, `fotos_reais/Jeans/`, `fotos_reais/Casual Shoes/`, `fotos_reais/Socks/`. Varia fundo, luz e posição. Usa JPG (o HEIC do iPhone não abre).
- [ ] Escreve `passo7_teste.py` e corre **uma vez, no fim**. Se depois mudares o modelo por causa deste resultado, o teste deixou de ser independente.

```python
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

# ---- fotografias reais tiradas por vos: fotos_reais/<classe>/*.jpg ----------------
pasta = os.path.join(c.PASTA, "fotos_reais")
linhas = []
for k, classe in enumerate(c.CLASSES):
    sub = os.path.join(pasta, classe)
    for nome in sorted(os.listdir(sub)) if os.path.isdir(sub) else []:
        img = ImageOps.exif_transpose(Image.open(os.path.join(sub, nome)))
        img = img.convert("RGB").resize((c.LADO, c.LADO))
        x = preprocess_input(np.asarray(img, dtype="float32")[None])
        p = final.predict(x, verbose=0)[0]
        linhas.append({"ficheiro": nome, "real": classe,
                       "prevista": c.CLASSES[p.argmax()],
                       "confianca": float(p.max()), "certo": p.argmax() == k})
if linhas:
    reais = pd.DataFrame(linhas)
    print(reais, "\nAccuracy em fotos reais:", reais["certo"].mean())
    guardar_folha("7_fotos_reais", reais)
```

**Como funciona:**

- Os três modelos são avaliados nas **mesmas** imagens de teste: é a comparação justa com as metas anteriores. Não compares com os 89,5% antigos, que vêm de outro conjunto de teste.
- **Especificidade** da matriz de confusão (linhas = real, colunas = previsto): FP da classe = soma da coluna menos a diagonal; TN = total menos linha menos coluna mais diagonal (a diagonal foi descontada duas vezes).
- **Diferenças pequenas:** o teste é avaliado uma só vez, por isso não há desvio-padrão. Para saberes se uma diferença entre modelos é relevante, compara-a com o desvio-padrão entre sementes que obtiveste na validação (Passos 4 e 5): se for menor, não afirmes que um modelo é melhor.
- **AUC:** "one-vs-rest": uma curva por classe e depois a média.
- **`7_erros.png`:** os erros mais confiantes. Olha para cada um: muitas vezes a etiqueta do catálogo é discutível (um polo é T-shirt ou camisa?).
- **Fotos reais:** é normal o resultado descer. O modelo só viu catálogo com fundo branco: chama-se diferença de domínio. O enunciado pede explicitamente esta limitação.

**Exemplo à mão.** Matriz com 2 classes, real x previsto: [[40, 10], [5, 45]]. Para a classe 0: TP=40, FN=10, FP=5, TN=45. Precision = 40/45 = 0,889; recall = 40/50 = 0,80; especificidade = 45/50 = 0,90; F1 = 2·0,889·0,80/(1,689) = 0,842. Refaz sozinho.

**Controlo:** Na tua matriz, que par de classes se confunde mais, e porquê?

---

### Passo 8. Aplicação web (local)

**Teoria:** slides 07 ("Deployment": streamlit.io).

- [ ] **8.1** Escreve `prever.py`:

```python
# prever.py - carregar o modelo e classificar uma imagem (sem nada de interface)
import json
import os

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo")


def carregar():
    modelo = tf.keras.models.load_model(os.path.join(PASTA, "clothsort.keras"))
    with open(os.path.join(PASTA, "classes.json"), encoding="utf-8") as f:
        info = json.load(f)
    return modelo, info["classes"], info["lado"]


def preparar(imagem, lado):
    """Exatamente o mesmo tratamento que as imagens de treino receberam."""
    imagem = ImageOps.exif_transpose(imagem)            # fotos de telemovel rodadas
    imagem = imagem.convert("RGB")                      # PNG transparente, cinzentos...
    return imagem.resize((lado, lado))


def classificar(modelo, classes, lado, imagem):
    x = np.asarray(preparar(imagem, lado), dtype="float32")[None]   # (1,224,224,3)
    x = preprocess_input(x)                             # [0,255] -> [-1,1], como no treino
    p = modelo.predict(x, verbose=0)[0]
    return dict(zip(classes, p.astype(float)))


if __name__ == "__main__":                              # teste rapido na consola
    import sys
    m, cl, lado = carregar()
    print(classificar(m, cl, lado, Image.open(sys.argv[1])))
```

- [ ] **8.2** Testa na consola, dentro da pasta `clothsort` (troca pelo caminho de uma foto tua):

```bash
conda run -n ic-meta3 python prever.py "fotos_reais/Jeans/foto1.jpg"
```

- [ ] **8.3** Escreve `app.py`:

```python
# app.py - aplicacao web ClothSort (correr com: streamlit run app.py)
import time

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

import prever

NOMES = {"Tshirts": "T-shirt", "Shirts": "Camisa", "Jeans": "Calças de ganga",
         "Casual Shoes": "Calçado casual", "Socks": "Meias"}
LIMIAR = 0.60                         # abaixo disto a aplicacao avisa que tem duvidas

st.set_page_config(page_title="ClothSort", page_icon="👕")


@st.cache_resource(show_spinner="A carregar o modelo...")
def obter_modelo():                   # so carrega uma vez, e nao a cada clique
    return prever.carregar()


modelo, classes, lado = obter_modelo()
if "historico" not in st.session_state:
    st.session_state.historico = []   # memoria desta sessao do utilizador

st.title("ClothSort")
st.write("Classificação automática de roupa para doação. Reconhece: "
         + ", ".join(NOMES.get(x, x) for x in classes) + ".")

modo = st.radio("Origem da imagem", ["Ficheiro", "Câmara"], horizontal=True)
if modo == "Ficheiro":
    ficheiros = st.file_uploader("Escolhe uma ou várias imagens",
                                 type=["jpg", "jpeg", "png", "webp"],
                                 accept_multiple_files=True)
else:
    foto = st.camera_input("Tira uma fotografia à peça, de preferência com fundo claro")
    ficheiros = [foto] if foto else []

for f in ficheiros:
    try:
        imagem = Image.open(f)
        inicio = time.time()
        prob = prever.classificar(modelo, classes, lado, imagem)
        ms = 1000 * (time.time() - inicio)
    except (UnidentifiedImageError, OSError):
        st.error(f"Não foi possível ler {f.name}. Experimenta outra imagem.")
        continue
    ordem = sorted(prob, key=prob.get, reverse=True)
    esq, dir_ = st.columns(2)
    esq.image(prever.preparar(imagem, lado), caption=f.name)
    dir_.metric("Classe prevista", NOMES.get(ordem[0], ordem[0]))
    dir_.write(f"Confiança: **{prob[ordem[0]]:.1%}** · {ms:.0f} ms")
    if prob[ordem[0]] < LIMIAR:
        dir_.warning("Confiança baixa: a peça pode não pertencer a nenhuma "
                     "das classes conhecidas.")
    for k in ordem:
        dir_.progress(prob[k], text=f"{NOMES.get(k, k)}: {prob[k]:.1%}")
    st.divider()
    registo = {"imagem": f.name, "classe": NOMES.get(ordem[0], ordem[0]),
               "confiança": f"{prob[ordem[0]]:.1%}"}
    if registo not in st.session_state.historico:
        st.session_state.historico.append(registo)

if st.session_state.historico:
    st.subheader("Imagens testadas nesta sessão")
    st.dataframe(pd.DataFrame(st.session_state.historico), hide_index=True)
    if st.button("Limpar histórico"):
        st.session_state.historico = []
        st.rerun()

st.caption("O modelo foi treinado com fotografias de catálogo (fundo branco). "
           "Em fotografias do dia a dia pode errar mais. As imagens não são guardadas.")
```

- [ ] **8.4** Corre localmente; abre em `http://localhost:8501`:

```bash
conda run -n ic-meta3 --no-capture-output streamlit run app.py
```

**Como funciona:**

- **Separação:** `prever.py` não sabe que existe uma página web. Assim testa-se sozinho.
- **O Streamlit corre o ficheiro inteiro a cada clique.** Daí `@st.cache_resource` (carrega o modelo uma só vez) e `st.session_state` (memória que sobrevive entre execuções).
- `preparar` repete o tratamento do Passo 1: RGB e 224x224. Depois, `preprocess_input` faz o mesmo que no Passo 2. Se a aplicação tratasse as imagens de forma diferente do treino, o modelo erraria sem dar qualquer mensagem de erro. `exif_transpose` roda as fotos de telemóvel para a posição certa.
- `[None]` acrescenta a dimensão do lote: (224,224,3) → (1,224,224,3).
- **Limiar 0,60:** a softmax soma sempre 1, por isso a rede tem de escolher uma das 5 classes mesmo que lhe mostres um cão. Aviso quando a confiança é baixa. Atenção: pode estar confiante e errada.
- **Requisitos i a v do enunciado:** (i) `file_uploader` e `camera_input`; (ii) `st.image`; (iii) `classificar`; (iv) `metric` e as barras; (v) vários ficheiros de uma vez e histórico.

```mermaid
flowchart LR
  A[Upload ou câmara] --> B[PIL: abre a imagem]
  B --> C[preparar: EXIF, RGB, 224x224]
  C --> D[preprocess_input: -1 a 1]
  D --> E[MobileNetV2 + AveragePooling 7x7 + Flatten: 1280 features]
  E --> F[Topo denso + softmax]
  F --> G[classes.json: nomes]
  G --> H[Classe + probabilidades]
```

- [ ] **8.5** Testa: JPG, PNG transparente, foto vertical do telemóvel, imagem que não é roupa, 3 ficheiros de uma vez, câmara, ficheiro que não é imagem.

---

### Passo 9. Publicar (Streamlit Community Cloud)

Não verifiquei as condições atuais do serviço; confirma no site.

- [ ] **9.1** Cria `requirements.txt` com as versões com que treinaste:

```
tensorflow-cpu==2.21.0
keras==3.15.1
streamlit==1.67.0
pandas==3.1.1
pillow
```
  Um `.keras` gravado numa versão pode não abrir noutra: por isso fixamos o Keras.

- [ ] **9.2** Cria um repositório **público** no GitHub só com: `app.py`, `prever.py`, `requirements.txt`, `README.md`, `modelo/clothsort.keras`, `modelo/classes.json`. **Não** metas o dataset nem `dados/`. O modelo deve ter cerca de 10 MB (o limite do GitHub é 100 MB por ficheiro).
- [ ] **9.3** Em share.streamlit.io: entra com o GitHub → *Create app* → repositório, ramo, `app.py` → *Advanced settings* → **Python 3.12**.
- [ ] **9.4** Abre o link numa janela anónima **e** no telemóvel com dados móveis. A câmara do browser só funciona em HTTPS (o link público tem).
- [ ] **9.5** Escreve o link no README e no relatório.
- [ ] **9.6** As aplicações gratuitas adormecem sem visitas: abre-a na manhã da defesa e depois da entrega.

**Se falhar:** *Manage app → Logs*. Erros prováveis: versão do Python diferente; caminho `modelo/` em falta no GitHub; falta de memória. Alternativa aceite no enunciado: Hugging Face Spaces.

---

## Parte F. Relatório

Máximo 15 páginas. Nunca escrevas um número que não esteja no Excel.

| Capítulo | Conteúdo | Origem | Págs |
|---|---|---|---|
| 1. Problema | Doação de roupa; dataset; qualidade; 508 duplicados; divisão; balanceamento; curva do tamanho; estado da arte com referências | Folhas `1_*`, `4_*` | 2-3 |
| 2. Metodologias | Transfer learning; MobileNetV2 e porquê; topo; Grid/Random/PSO/ABA; o defeito da SwarmPackagePy | `2_arquiteturas`, Parte C | 2-3 |
| 3. Arquitetura | Estrutura de ficheiros; fluxo de dados; diagrama do Passo 8; persistência | Passos 0, 6, 8 | 1-2 |
| 4. Implementação | Codificação, função objetivo, orçamento, Excel, interface | Passos 5, 8 | 2 |
| 5. Resultados | Sensibilidade; métodos; tamanho; balanceamento; teste; matrizes; erros | `5_*`, `6_*`, `7_*` | 4 |
| 6. Conclusões | Responde às falhas das metas 1 e 2; limitações; fotos reais; futuro | `7_fotos_reais` | 1 |
| Referências | Slides, fichas, Kaggle, Sandler et al. 2018 (MobileNetV2), Kennedy e Eberhart 1995 (PSO), Keras, Streamlit | - | 1 |

Regra para cada resultado: **o que se vê → porque acontece → o que se decidiu**. Exemplo: "O F1 macro foi X ± Y com 25% dos dados e W ± Z com 100%. Como os intervalos se sobrepõem, ... Decidimos ..."

Evita "sucesso absoluto", "excelente", "superior" sem números e desvios-padrão.

---

## Parte G. Anexo de IA generativa

O enunciado **permite** IA desde que documentada, e pede texto integral, resposta, análise crítica, contributo e **link sem login**. Esta conversa conta e tem de ser declarada, tal como outras ferramentas que tu ou o David usem. Omiti-la é o maior risco evitável da entrega.

O enunciado sugere organizar por tarefas. Para cada uma:

| Campo | Preencher com |
|---|---|
| Ferramenta e data | Claude Code (Claude Opus 5.5), 28/11/2026 |
| Tarefa | Ex.: planeamento e código base da meta 3 |
| Prompt | Texto integral da tua mensagem |
| Resposta | Este guia e as respostas da conversa |
| Análise crítica | O que estava certo, errado ou mudaste. Ex.: a 1.ª versão do Passo 2 esgotou a memória; os passos 2 a 9 não vinham testados |
| Contributo | Que ficheiros usaste, adaptaste ou reescreveste |
| Link | Público e sem login |

Para o link: confirma se consegues partilhar a conversa publicamente. Se não, publica o prompt e este guia num repositório público do GitHub, e pergunta ao docente se aceita. Testa o link em janela anónima.

---

## Parte H. Entrega

- [ ] Relatório PDF (máx. 15 páginas) + anexo de IA
- [ ] Código-fonte (`.py`, não `.py.txt`), sem caminhos pessoais
- [ ] `modelo/clothsort.keras` e `modelo/classes.json` (apaga os modelos intermédios do ZIP, se for grande)
- [ ] `resultados/resultados_meta3.xlsx` e os gráficos
- [ ] README com o link público e como correr
- [ ] **Sem** o dataset
- [ ] Abrir o ZIP noutra pasta e correr `streamlit run app.py`
- [ ] Submeter antes das 18h00 de domingo e guardar o comprovativo

---

## Parte I. Preparação da defesa

Tu e o David devem responder a **todas**, sem divisões.

1. **Porque usaram MLP antes e agora uma CNN?** C.1 e C.2: assume o erro e mostra a tabela do Passo 7.
2. **O que faz `include_top=False`?** Remove o classificador de 1000 classes; fica o extrator.
3. **O que significa congelar?** Os pesos não recebem gradiente. A base não muda.
4. **Porquê MobileNetV2?** Tabela do Passo 2 e a memória do alojamento.
5. **Porquê AveragePooling2D antes do Flatten?** 164 mil contra 8 milhões de pesos.
6. **Como garantem que o teste é independente?** Grupos, duplicados removidos, `assert`, e só é usado no Passo 7.
7. **Porquê F1 macro?** Tshirts são 49% do teste.
8. **Porque não balancearam o teste?** Deve refletir a realidade.
9. **O que é o pbest e o gbest?** Melhor posição da partícula e do enxame.
10. **O que acontece com w grande?** Mais exploração, risco de não convergir.
11. **Porque não usaram o `pso` da biblioteca?** Pbest único e gbest alterado por referência; 85 em 200 execuções na experiência da Parte A.
12. **Porque é que o lr está em escala logarítmica?** Passo 5, ponto 1.
13. **PSO foi melhor do que Random?** Responde com a média ± desvio da folha `5_resumo`.
14. **Porque fazem 1 - F1?** Os enxames minimizam.
15. **O que é o dropout? Está ativo na previsão?** Não.
16. **Porque não fizeram fine-tuning?** C.3: o enunciado diz "se aplicável"; a cache de features permitiu a otimização; risco de overfitting com cerca de 1765 imagens.
17. **Porque é que todas as imagens passam por `preprocess_input`?** A MobileNetV2 foi treinada com valores em [-1, 1]; o tratamento tem de ser igual no treino e na aplicação.
18. **O que acontece se eu enviar a foto de um gato?** A softmax obriga a escolher; por isso há o limiar, que não é infalível.
19. **Como sabe a app o nome da classe?** `classes.json`.
20. **Porque falha nas fotos reais?** Diferença de domínio: só viu fundo branco.
21. **Se tivessem mais tempo?** Treinar com fotos reais, classe "outro", mais classes.
22. **Que parte foi feita com IA?** Responde com verdade e aponta para o anexo.

**Treino final:** apaga `passo5_otimizacao.py` (guarda uma cópia!) e tenta reescrever de memória `descodificar`, `Objetivo` e `pso`. Se conseguires, dominas o trabalho.
