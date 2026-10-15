"""
Caminhos centralizados do projeto.

Os dados NÃO ficam no repositório. A raiz dos dados é definida, nesta ordem, por:
    1. variável de ambiente TGB_DATA_DIR;
    2. linha TGB_DATA_DIR=... no arquivo .env na raiz do repositório;
    3. pasta data/ dentro do repositório (padrão).

Com o Google Drive para desktop, aponte TGB_DATA_DIR para a pasta sincronizada,
por exemplo:  TGB_DATA_DIR=G:/Meu Drive/TCC/dados
"""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def _ler_env(chave: str) -> str | None:
    if os.environ.get(chave):
        return os.environ[chave]
    arquivo_env = ROOT_DIR / ".env"
    if arquivo_env.exists():
        for linha in arquivo_env.read_text(encoding="utf-8").splitlines():
            linha = linha.strip()
            if linha.startswith(f"{chave}="):
                return linha.split("=", 1)[1].strip().strip('"').strip("'")
    return None


DATA_DIR = Path(_ler_env("TGB_DATA_DIR") or ROOT_DIR / "data")

# ------------------------------
# Dados brutos (Kaggle: Home Credit - Credit Risk Model Stability)
# ------------------------------

RAW_DIR = DATA_DIR / "raw"
RAW_TRAIN = RAW_DIR / "parquet_files" / "train"
RAW_TEST = RAW_DIR / "parquet_files" / "test"
RAW_CSV_TRAIN = RAW_DIR / "csv_files" / "train"  # usado apenas pelos notebooks iniciais da etapa 01

# ------------------------------
# Dados intermediários (checkpoints do pipeline)
# ------------------------------

INTERIM_DIR = DATA_DIR / "interim"
AMOSTRA_ESTRATIFICADA = INTERIM_DIR / "02_amostra_estratificada"
FEATURES_JANELA = INTERIM_DIR / "03_features_por_janela"
FEATURES_FOTO = INTERIM_DIR / "03_features_por_foto"
FEATURES_COMPLETAS = INTERIM_DIR / "03_features_completas"
BASE_FINAL = INTERIM_DIR / "04_base_final"            # base_join_1 ... base_join_7
BASE_TRATADA = INTERIM_DIR / "05_base_tratada"
BASE_CATEGORIZADA = INTERIM_DIR / "06_base_categorizada"
TEMP_DIR = DATA_DIR / "temp"

# ------------------------------
# Dados finais
# ------------------------------

PROCESSED_DIR = DATA_DIR / "processed"
BASE_MODELAGEM = PROCESSED_DIR / "08_base_modelagem"
BASE_MODELAGEM_TRATADA = PROCESSED_DIR / "08_base_modelagem_tratada"
DADOS_COM_SCORE = PROCESSED_DIR / "09_dados_com_score"

# ------------------------------
# Saídas versionadas no git (tabelas, gráficos, análises)
# ------------------------------

REPORTS_DIR = ROOT_DIR / "reports"


if __name__ == "__main__":
    for nome, valor in list(globals().items()):
        if nome.isupper() and isinstance(valor, Path):
            print(f"{nome:<24} {'OK ' if valor.exists() else '-- '} {valor}")
