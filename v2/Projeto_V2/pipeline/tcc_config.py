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


# ---------------------------------------------------------------------------
# Fase 2: features point-in-time
# ---------------------------------------------------------------------------
# Todas as regras abaixo vêm de achados medidos no perfil da Fase 1
# (Projeto_V2/documentacao/fase_1/fase1_relatorio.html).

# Código que o Kaggle usa como "sem informação" nas categóricas mascaradas (moda de 53 colunas).
DESCONHECIDO = "a55475b1"

# Datas fora deste intervalo são sentinelas (1900-01-01, 1900-01-15, 2098-01-15) e viram nulo.
DATA_MIN_VALIDA = "1901-01-01"
DATA_MAX_VALIDA = "2050-12-31"

# Datas de consulta/atualização: ficam de 0 a +14 dias depois da decisão em quase todos os
# registros. São metadados da extração, não eventos do cliente: saem das features.
COLUNAS_METADADO: Dict[str, List[str]] = {
    "static_cb_0": ["assignmentdate_4527235D", "responsedate_4527233D", "responsedate_1012D",
                    "responsedate_4917613D"],
    "tax_registry_a_1": ["recorddate_4527225D"],
    "credit_bureau_a_1": ["refreshdate_3813885D", "lastupdate_1112D", "lastupdate_388D"],
    "credit_bureau_b_1": ["lastupdate_260D"],
}

# Datas planejadas (vencimento, fim previsto): ficar depois da decisão é legítimo.
# Viram "dias até" a data, em vez de "dias desde".
DATAS_PLANEJADAS: Dict[str, List[str]] = {
    "credit_bureau_a_1": ["dateofcredend_289D", "dateofcredend_353D"],
    "credit_bureau_b_1": ["contractmaturitydate_151D"],
    "deposit_1": ["contractenddate_991D"],
}

JANELAS_MESES = (3, 6, 12)        # a janela de 1 mês da V1 fica vazia para quase todos os casos
LIMITE_ALTA_CARDINALIDADE = 200   # categóricas acima disso viram só contagem de distintos
TOP_CATEGORIAS = 5                # contagens por categoria: as 5 mais frequentes em DES

# Conjuntos de features. Tipos:
#   caso      - 1 linha por caso na origem: colunas tratadas, sem agregação
#   pessoa    - person_1: linha do requerente (num_group1 = 0) + contagem de pessoas ligadas
#   historico - várias linhas por caso: agregação por case_id, com corte temporal e janelas
#   fiscal    - registros fiscais padronizados (valor, empregador, data) e agregados
# Âncora = data do evento do registro. Registros com âncora >= date_decision são descartados;
# registros sem âncora ficam no histórico, mas fora das janelas.
CONJUNTOS_FEATURES: Dict[str, dict] = {
    "static": {"tipo": "caso", "fonte": "static_0", "prefixo": "st"},
    "static_cb": {"tipo": "caso", "fonte": "static_cb_0", "prefixo": "cb"},
    "pessoa": {"tipo": "pessoa", "fonte": "person_1", "prefixo": "pe"},
    "pessoa_detalhe": {"tipo": "historico", "fonte": "person_2", "prefixo": "pe2"},
    "pedidos": {"tipo": "historico", "fonte": "applprev_1", "prefixo": "ap",
                "ancora": "creationdate_885D"},
    "pedidos_detalhe": {"tipo": "historico", "fonte": "applprev_2", "prefixo": "ap2",
                        "ancora_pai": {"fonte": "applprev_1", "coluna": "creationdate_885D"}},
    # Bureau A mistura contrato ativo (739D) e encerrado (181D) na mesma linha.
    "bureau_a": {"tipo": "historico", "fonte": "credit_bureau_a_1", "prefixo": "ba",
                 "ancora_expr": "coalesce(dateofcredstart_739D, dateofcredstart_181D)"},
    # Pares ano/mês verificados no dado: (1139T, 158T) e (507T, 706T). O mês só conta
    # se terminou antes da decisão (ancora_fim_mes).
    "bureau_a_pagamentos": {"tipo": "historico", "fonte": "credit_bureau_a_2", "prefixo": "ba2",
                            "ancora_expr": "coalesce(make_date(int(pmts_year_1139T), int(pmts_month_158T), 1), "
                                           "make_date(int(pmts_year_507T), int(pmts_month_706T), 1))",
                            "ancora_fim_mes": True,
                            "excluir": ["pmts_year_1139T", "pmts_month_158T", "pmts_year_507T", "pmts_month_706T"]},
    "bureau_b": {"tipo": "historico", "fonte": "credit_bureau_b_1", "prefixo": "bb",
                 "ancora": "contractdate_551D"},
    "bureau_b_pagamentos": {"tipo": "historico", "fonte": "credit_bureau_b_2", "prefixo": "bb2",
                            "ancora": "pmts_date_1107D"},
    # Provedores A e C têm a mesma escala de valores (mediana ~1.400, máximo 87.115,6) e
    # cobrem períodos complementares: unificados. B (valores ~10x maiores, só 2020) fica à parte.
    "fiscal_ac": {"tipo": "fiscal", "prefixo": "fac", "janelas": False, "partes": [
        {"fonte": "tax_registry_a_1", "valor": "amount_4527230A", "empregador": "name_4527232M", "data": None},
        {"fonte": "tax_registry_c_1", "valor": "pmtamount_36A", "empregador": "employername_160M",
         "data": "processingdate_168D"},
    ]},
    "fiscal_b": {"tipo": "fiscal", "prefixo": "fb", "janelas": False, "partes": [
        {"fonte": "tax_registry_b_1", "valor": "amount_4917619A", "empregador": "name_4917606M",
         "data": "deductiondate_4917603D"},
    ]},
    "deposito": {"tipo": "historico", "fonte": "deposit_1", "prefixo": "dp", "ancora": "openingdate_313D"},
    "cartao_debito": {"tipo": "historico", "fonte": "debitcard_1", "prefixo": "dc", "ancora": "openingdate_857D"},
    "outros": {"tipo": "historico", "fonte": "other_1", "prefixo": "ot"},
}


def fontes_do_conjunto(conjunto: str) -> List[str]:
    d = CONJUNTOS_FEATURES[conjunto]
    return [p["fonte"] for p in d["partes"]] if d["tipo"] == "fiscal" else [d["fonte"]]


def nome_feature(prefixo: str, *partes: str) -> str:
    """('ap', 'credamount_590A', 'max', '6m') -> 'ap__credamount_590A__max__6m'"""
    return "__".join([prefixo, *[p for p in partes if p]])


def slug(valor) -> str:
    """Valor de categoria -> pedaço de nome de coluna: 'PRIMARY_MOBILE' -> 'primary_mobile'."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(valor)).strip("_").lower()
    return (s or "vazio")[:30]
