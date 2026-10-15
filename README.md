# TCC — Modelo de Risco de Crédito (Estatística)

Trabalho de conclusão do curso de graduação em Estatística. O trabalho desenvolve um modelo de
risco de crédito (inadimplência) com a base pública **Home Credit – Credit Risk Model Stability**.
O pipeline vai da engenharia de dados em PySpark até a estimação e comparação de um
**modelo logístico** com um **XGBoost**.

## Pipeline

| Etapa | Pasta | O que faz | Lê | Gera |
|---|---|---|---|---|
| 01 | `pipeline/01_engenharia_dados` | Leitura das bases, conversão CSV→parquet, perfis das variáveis, IV/WoE | `RAW_TRAIN` | `reports/01_engenharia_dados/` |
| 02 | `pipeline/02_amostra_estratificada` | Amostra estratificada da tabela base | `RAW_TRAIN` | `AMOSTRA_ESTRATIFICADA` |
| 03 | `pipeline/03_features` | Features por janela (1M/3M/6M) e por foto mensal (2019-06 a 2020-03), por tabela | `RAW_TRAIN` | `FEATURES_JANELA`, `FEATURES_FOTO`, `FEATURES_COMPLETAS` |
| 04 | `pipeline/04_base_final` | Joins sucessivos das features com a amostra (`base_join_1` … `base_join_7`) | `AMOSTRA_ESTRATIFICADA`, `FEATURES_COMPLETAS` | `BASE_FINAL/base_join_7` |
| 05–06 | `pipeline/05_tratamento_categorizacao` | Tratamento (nulos, tipos) e categorização via *optimal binning* | `BASE_FINAL`, `BASE_TRATADA` | `BASE_TRATADA`, `BASE_CATEGORIZADA` |
| 07 | `pipeline/07_selecao_covariaveis` | V de Cramér/IV (categóricas), Pearson e importância (numéricas) | `BASE_CATEGORIZADA` | `reports/07_selecao_covariaveis/` |
| 08 | `pipeline/08_base_modelagem` | Base de modelagem e verificação por safra | `BASE_CATEGORIZADA`, `RAW_TRAIN` | `BASE_MODELAGEM` |
| 09 | `pipeline/09_modelagem` | Regressão logística, XGBoost e alinhamento dos scores | `BASE_MODELAGEM_TRATADA` | `DADOS_COM_SCORE`, `reports/09_modelagem/` |

Os nomes em `MAIÚSCULAS` são constantes de [`src/tgb/config.py`](src/tgb/config.py). Nenhum script
usa caminho absoluto.

Outras pastas:
- `pipeline/_arquivo/`: versões anteriores mantidas por histórico.
- `pipeline/_referencias/scripts_renato/`: scripts de referência de **Renato Fileto**, usados como
  base para a engenharia com Spark (créditos ao autor).
- `reports/`: saídas versionadas (perfis `.xlsx`, análises `.txt`, coeficientes, gráficos ROC/KS).
- `docs/`: documentos do projeto, dicionário de variáveis (`feature_definitions.csv`) e [referências](docs/referencias.md).

## Dados

Os dados **não** ficam no repositório (`data/` está no `.gitignore`).

### 1. Dados brutos: Kaggle (público)

Competição: <https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/data>

```bash
pip install kaggle          # e configure ~/.kaggle/kaggle.json
python scripts/download_data.py
```

### 2. Dados intermediários: Google Drive

Os checkpoints (≈2 GB em parquet) ficam no Google Drive, para não ser preciso reprocessar tudo.
Com o [Google Drive para desktop](https://www.google.com/drive/download/), a pasta do Drive aparece
como um disco local e o Spark lê dela diretamente.

```
<TGB_DATA_DIR>/
├── raw/parquet_files/{train,test}/         # Kaggle
├── interim/
│   ├── 02_amostra_estratificada/
│   ├── 03_features_completas/{applrev/applrev_completa,bureau_b1,bureau_b2,person,static,static_cb,tax_registry}/
│   ├── 04_base_final/base_join_7/
│   ├── 05_base_tratada/
│   └── 06_base_categorizada/
└── processed/
    ├── 08_base_modelagem/
    ├── 08_base_modelagem_tratada/
    └── 09_dados_com_score/
```

Para gerar essa estrutura a partir da pasta antiga do projeto:

```bash
python scripts/organizar_dados.py --origem "C:/caminho/antigo/TGB" --destino "G:/Meu Drive/TCC/dados" --dry-run
```

## Como rodar

```bash
git clone https://github.com/juli4n03/tcc-risco-credito.git
cd tcc-risco-credito
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt     # instala também o pacote local `tgb`

copy .env.example .env              # ajuste TGB_DATA_DIR
python -m tgb.config                # mostra os caminhos e se cada um existe
```

Requisitos do PySpark no Windows: Java 11/17 e `winutils.exe` (`HADOOP_HOME`).

## Observações

- Os notebooks das etapas 01–03 foram mantidos com as saídas da execução original, que ainda
  mostram os caminhos antigos da máquina onde rodaram. O código já usa o `config`.
- `pipeline/01_engenharia_dados/20250122_Information_Value_WOE.ipynb` lê uma base sumarizada
  externa (`Bases Sumarizadas - TGA`), que não faz parte deste pipeline.
