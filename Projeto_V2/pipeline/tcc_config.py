"""
Configuração central do pipeline da V2.

Módulo Python puro (sem Spark): pode ser importado pelos notebooks do Databricks,
pelo Databricks Connect e pelos testes locais. Tudo o que é parâmetro do pipeline
(fontes, nomes no Unity Catalog, regras de tipo, períodos da partição) mora aqui.
"""

import csv
import re
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Unity Catalog
# ---------------------------------------------------------------------------

# Free Edition: um único catálogo, então as camadas viram schemas com prefixo.
CATALOGO = "workspace"
PREFIXO_SCHEMA = "tcc"
CAMADAS = ("bronze", "silver", "gold", "ml", "relatorios")

VOLUME_RAW = "/Volumes/workspace/00_dados/v2_projeto/parquet_files/train"


def schema(camada: str, catalogo: str = CATALOGO, prefixo: str = PREFIXO_SCHEMA) -> str:
    """'bronze' -> 'workspace.tcc_bronze'"""
    if camada not in CAMADAS:
        raise ValueError(f"Camada desconhecida: {camada}")
    return f"{catalogo}.{prefixo}_{camada}"


def tabela(camada: str, nome: str, catalogo: str = CATALOGO, prefixo: str = PREFIXO_SCHEMA) -> str:
    """('bronze', 'deposit_1') -> 'workspace.tcc_bronze.deposit_1'"""
    return f"{schema(camada, catalogo, prefixo)}.{nome}"


# ---------------------------------------------------------------------------
# Fontes (bronze)
# ---------------------------------------------------------------------------

# nome da tabela bronze -> arquivos de origem no Volume e se recebe liquid clustering.
# As mais pesadas vêm primeiro: o for_each do Job dispara na ordem da lista,
# então o tempo total fica perto do tempo da maior tabela.
FONTES: Dict[str, dict] = {
    "credit_bureau_a_2": {"arquivos": "train_credit_bureau_a_2_*.parquet", "cluster": True},
    "credit_bureau_a_1": {"arquivos": "train_credit_bureau_a_1_*.parquet", "cluster": True},
    "applprev_1": {"arquivos": "train_applprev_1_*.parquet", "cluster": True},
    "applprev_2": {"arquivos": "train_applprev_2.parquet", "cluster": True},
    "train_base": {"arquivos": "train_base.parquet", "cluster": False},
    "static_0": {"arquivos": "train_static_0_*.parquet", "cluster": False},
    "static_cb_0": {"arquivos": "train_static_cb_0.parquet", "cluster": False},
    "person_1": {"arquivos": "train_person_1.parquet", "cluster": False},
    "person_2": {"arquivos": "train_person_2.parquet", "cluster": False},
    "credit_bureau_b_1": {"arquivos": "train_credit_bureau_b_1.parquet", "cluster": False},
    "credit_bureau_b_2": {"arquivos": "train_credit_bureau_b_2.parquet", "cluster": False},
    "tax_registry_a_1": {"arquivos": "train_tax_registry_a_1.parquet", "cluster": False},
    "tax_registry_b_1": {"arquivos": "train_tax_registry_b_1.parquet", "cluster": False},
    "tax_registry_c_1": {"arquivos": "train_tax_registry_c_1.parquet", "cluster": False},
    "deposit_1": {"arquivos": "train_deposit_1.parquet", "cluster": False},
    "debitcard_1": {"arquivos": "train_debitcard_1.parquet", "cluster": False},
    "other_1": {"arquivos": "train_other_1.parquet", "cluster": False},
}

CASOS_TRAIN_BASE = 1_526_659
MAUS_TRAIN_BASE = 47_994


def origem(fonte: str) -> str:
    """Caminho (com glob) dos parquets de uma fonte no Volume."""
    return f"{VOLUME_RAW}/{FONTES[fonte]['arquivos']}"


def resolver_fontes(parametro: str) -> List[str]:
    """
    Converte o parâmetro `fontes` do Job em lista.

    'todas' (ou vazio) -> todas as fontes, na ordem de FONTES.
    'deposit_1,other_1' -> só essas, validando os nomes.
    """
    parametro = (parametro or "").strip()
    if parametro in ("", "todas"):
        return list(FONTES)

    pedidas = [f.strip() for f in parametro.split(",") if f.strip()]
    desconhecidas = [f for f in pedidas if f not in FONTES]
    if desconhecidas:
        raise ValueError(f"Fontes desconhecidas: {desconhecidas}. Válidas: {list(FONTES)}")
    return pedidas


# ---------------------------------------------------------------------------
# Tipos
# ---------------------------------------------------------------------------

# Sufixo NPL 'D' = data. No parquet do Kaggle essas colunas chegam como string.
_PADRAO_DATA = re.compile(r"_\d+D$")
COLUNAS_DATA_EXTRAS = ("date_decision",)


def eh_coluna_data(coluna: str) -> bool:
    return coluna in COLUNAS_DATA_EXTRAS or bool(_PADRAO_DATA.search(coluna))


def tipo_alvo(coluna: str, tipo_atual: str) -> Optional[str]:
    """
    Tipo para o qual a coluna deve ser convertida na bronze, ou None se fica como está.

    Hoje a única regra é string -> date nas colunas de data. As demais já chegam
    tipadas do parquet (double, bigint, boolean, string).
    """
    if eh_coluna_data(coluna) and tipo_atual == "string":
        return "date"
    return None


# ---------------------------------------------------------------------------
# Dicionário de variáveis (comentários de coluna no Unity Catalog)
# ---------------------------------------------------------------------------

ARQUIVO_DICIONARIO = Path(__file__).resolve().parent / "dados" / "feature_definitions.csv"


def carregar_dicionario(caminho: Path = ARQUIVO_DICIONARIO) -> Dict[str, str]:
    """feature_definitions.csv do Kaggle -> {variavel: descricao}."""
    with open(caminho, encoding="utf-8", newline="") as arquivo:
        return {
            linha["Variable"].strip(): linha["Description"].strip()
            for linha in csv.DictReader(arquivo)
            if linha.get("Variable")
        }


# ---------------------------------------------------------------------------
# Partição da spine (desenho A do documento de recomendações, seção 4.0)
# ---------------------------------------------------------------------------

MES_INICIO_OOT = 202001      # OOT = safras de 2020
MES_INICIO_OOT_B = 202004    # OOT reportado em dois blocos: 2020-01..03 e 2020-04..10
PROPORCAO_DES = 0.70         # DES/OOS 70/30 dentro de cada MONTH x target
SEMENTE_PARTICAO = "tcc-v2"  # entra no hash: mudar a semente muda a partição


def periodo(month: int) -> str:
    """Bloco temporal da safra: DEV (2019), OOT_A (2020-01..03), OOT_B (2020-04..10)."""
    if month >= MES_INICIO_OOT_B:
        return "OOT_B"
    if month >= MES_INICIO_OOT:
        return "OOT_A"
    return "DEV"
