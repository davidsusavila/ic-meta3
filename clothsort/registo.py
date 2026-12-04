import os
import pandas as pd
import config as c

def guardar_folha(nome, tabela):
    if os.path.exists(c.EXCEL):
        escritor = pd.ExcelWriter(c.EXCEL, engine="openpyxl", mode="a",
                                  if_sheet_exists="replace")
    else:
        escritor = pd.ExcelWriter(c.EXCEL, engine="openpyxl")
    with escritor:
        tabela.to_excel(escritor, sheet_name=nome, index=False)
    print(f"[Excel] folha '{nome}' com {len(tabela)} linhas")