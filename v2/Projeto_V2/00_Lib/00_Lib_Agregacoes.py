# Databricks notebook source
# MAGIC %md
# MAGIC # Biblioteca de Agregações — Projeto V2
# MAGIC
# MAGIC Módulo compartilhado pelos notebooks da etapa `01_Projeto_V2_Granularidade`.
# MAGIC
# MAGIC Use com `%run ../00_Lib/00_Lib_Agregacoes` no topo de cada notebook.
# MAGIC
# MAGIC ## O que mudou em relação à versão anterior
# MAGIC
# MAGIC | Antes | Agora |
# MAGIC |---|---|
# MAGIC | Funções copiadas em 16 notebooks | Definidas uma vez aqui |
# MAGIC | Categóricas só com `countDistinct` | + moda, `num_letras` (min/max), total de registros |
# MAGIC | Sem recorte temporal | Janelas de 1, 3 e 6 meses ancoradas em `date_decision` |
# MAGIC | Datas só com amplitude interna | + `diff` contra a data de referência |
# MAGIC | Nível 2 com 42 combinações por coluna | Estágio 2 podado por tipo de métrica |
# MAGIC | `variance` **e** `stddev` | Só `stddev` (`variance` é redundante) |
# MAGIC | Prefixos digitados à mão (erravam) | Derivados de `CONFIG_TABELAS` |

# COMMAND ----------

import re
from functools import reduce
from typing import Dict, List, Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuração por tabela
# MAGIC
# MAGIC Fonte única de verdade: prefixo, nível hierárquico e âncora temporal.
# MAGIC
# MAGIC `data_ancora` é a coluna que marca **quando o evento aconteceu** — é contra ela que as
# MAGIC janelas de 1/3/6 meses são medidas. `None` significa que a tabela não tem evento datado
# MAGIC (cadastro puro ou detalhe sem data), e nesse caso nenhuma janela é gerada.

# COMMAND ----------

CONFIG_TABELAS: Dict[str, dict] = {
    # --- Nível 0: já vêm na granularidade de case_id, não agregam ---
    "static_0": {
        "prefixo": "static",
        "nivel": 0,
        "data_ancora": None,
        "saida": "Static_agg",
        "origem": "train_static_0_*.parquet",
    },
    "static_cb": {
        "prefixo": "static_cb",
        "nivel": 0,
        "data_ancora": None,
        "saida": "Static_CB_agg",
        "origem": "train_static_cb_0.parquet",
    },
    # --- Nível 1: um agrupamento (case_id) ---
    "applprev_1": {
        "prefixo": "applprev",
        "nivel": 1,
        "data_ancora": "creationdate_885D",
        "saida": "Applprev_1_0_agg",
        "origem": "train_applprev_1_*.parquet",
    },
    "credit_bureau_a_1": {
        "prefixo": "credit_bureau_a",
        "nivel": 1,
        "data_ancora": "dateofcredstart_181D",
        "saida": "Credit_Bureau_A_1_agg",
        "origem": "train_credit_bureau_a_1_*.parquet",
    },
    "credit_bureau_b_1": {
        "prefixo": "credit_bureau_b",
        "nivel": 1,
        "data_ancora": "contractdate_551D",
        "saida": "Credit_Bureau_B_1_agg",
        "origem": "train_credit_bureau_b_1.parquet",
    },
    "person_1": {
        # Cadastral: data de nascimento não é evento, não faz sentido janelar.
        "prefixo": "person",
        "nivel": 1,
        "data_ancora": None,
        "saida": "Person_1_agg",
        "origem": "train_person_1.parquet",
    },
    "debitcard_1": {
        "prefixo": "debitcard",
        "nivel": 1,
        "data_ancora": "openingdate_857D",
        "saida": "debitcard_agg",
        "origem": "train_debitcard_1.parquet",
    },
    "deposit_1": {
        "prefixo": "deposit",
        "nivel": 1,
        "data_ancora": "openingdate_313D",
        "saida": "deposit_agg",
        "origem": "train_deposit_1.parquet",
    },
    "other_1": {
        # Sem nenhuma coluna de data na origem.
        "prefixo": "other",
        "nivel": 1,
        "data_ancora": None,
        "saida": "other_agg",
        "origem": "train_other_1.parquet",
    },
    "tax_registry_a": {
        "prefixo": "tax_registry_a",
        "nivel": 1,
        "data_ancora": "recorddate_4527225D",
        "saida": "Tax_Registry_A_agg",
        "origem": "train_tax_registry_a_1.parquet",
    },
    "tax_registry_b": {
        "prefixo": "tax_registry_b",
        "nivel": 1,
        "data_ancora": "deductiondate_4917603D",
        "saida": "Tax_Registry_B_agg",
        "origem": "train_tax_registry_b_1.parquet",
    },
    "tax_registry_c": {
        "prefixo": "tax_registry_c",
        "nivel": 1,
        "data_ancora": "processingdate_168D",
        "saida": "Tax_Registry_C_agg",
        "origem": "train_tax_registry_c_1.parquet",
    },
    # --- Nível 2: dois agrupamentos (case_id, num_group1) ---
    "applprev_2": {
        "prefixo": "applprev_2",
        "nivel": 2,
        "data_ancora": None,
        "saida": "Applprev_2_agg",
        "origem": "train_applprev_2.parquet",
    },
    "credit_bureau_a_2": {
        "prefixo": "credit_bureau_a_2",
        "nivel": 2,
        "data_ancora": None,
        "saida": "Credit_Bureau_A_2_agg",
        "origem": "train_credit_bureau_a_2_*.parquet",
    },
    "credit_bureau_b_2": {
        "prefixo": "credit_bureau_b_2",
        "nivel": 2,
        "data_ancora": "pmts_date_1107D",
        "saida": "Credit_Bureau_B_2_agg",
        "origem": "train_credit_bureau_b_2.parquet",
    },
    "person_2": {
        "prefixo": "person_2",
        "nivel": 2,
        "data_ancora": None,
        "saida": "Person_2_agg",
        "origem": "train_person_2.parquet",
    },
}

# Caminhos base no Unity Catalog
VOLUME = "/Volumes/workspace/00_dados/v2_projeto/parquet_files"
PATH_RAW = f"{VOLUME}/train"
PATH_PROCESSED = f"{VOLUME}/train_processed"

# Colunas que nunca viram feature
COLUNAS_CHAVE = ["case_id", "num_group1", "num_group2", "date_decision"]

# Janelas retrospectivas, em meses (metodologia do TCC, seção 4.1)
JANELAS_MESES = [1, 3, 6]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Classificação de colunas pelo sufixo NPL
# MAGIC
# MAGIC Substitui `mapear_colunas_robusto` e `mapear_colunas_agg`, que diferiam apenas no regex.
# MAGIC
# MAGIC Diferente da versão anterior, o sufixo é procurado **no fim do nome** (`$`) e não em
# MAGIC qualquer posição — evita que uma letra no meio do nome classifique a coluna errada.
# MAGIC O grupo `outras` agora é devolvido explicitamente para inspeção em vez de sumir.

# COMMAND ----------

REGRAS_NPL = {
    "P": "numericas",
    "A": "numericas",
    "T": "numericas",
    "D": "datas",
    "M": "categoricas",
    "L": "categoricas",
}


def mapear_colunas_npl(colunas: List[str], modo: str = "bruto") -> Dict[str, List[str]]:
    """
    Classifica colunas pelo sufixo NPL do Home Credit.

    modo="bruto"     -> nomes originais, ex. 'credlmt_230A'
    modo="agregado"  -> nomes já sufixados, ex. 'credit_bureau_a_credlmt_230A_mean'

    Colunas-chave e qualquer nome sem sufixo NPL reconhecível caem em 'outras'.
    """
    grupos: Dict[str, List[str]] = {
        "numericas": [],
        "categoricas": [],
        "datas": [],
        "outras": [],
    }

    if modo == "bruto":
        # Sufixo NPL no fim do nome: 'credlmt_230A' -> A
        padrao = re.compile(r"_\d+([PADTML])$")
    else:
        # Nome agregado: procura o sufixo NPL seguido do nome da métrica
        padrao = re.compile(r"_\d+([PADTML])_")

    for coluna in colunas:
        if coluna in COLUNAS_CHAVE:
            grupos["outras"].append(coluna)
            continue

        match = padrao.search(coluna)
        if match:
            grupos[REGRAS_NPL[match.group(1)]].append(coluna)
        else:
            grupos["outras"].append(coluna)

    return grupos


def normalizar_datas(df: DataFrame, colunas_data: List[str]) -> DataFrame:
    """
    Converte as colunas de sufixo `D` para o tipo `date`.

    No Parquet do Home Credit essas colunas chegam como **string**. A versão
    anterior agregava sobre elas sem cast, e funcionava por acidente: `F.datediff`
    e as comparações faziam cast implícito, e `min`/`max` sobre string ISO
    coincidem com a ordem cronológica. Mas as colunas `_latest` e `_less` ficavam
    gravadas como string (confirmado no Delta log de `deposit_agg`), o que quebra
    qualquer aritmética de data a jusante.

    O cast explícito também é mais rápido: comparação de datas em vez de string.
    """
    tipos = dict(df.dtypes)
    for coluna in colunas_data:
        if tipos.get(coluna) == "string":
            df = df.withColumn(coluna, F.to_date(F.col(coluna)))
    return df


def relatar_grupos(grupos: Dict[str, List[str]], titulo: str = "Classificação NPL") -> None:
    """Imprime o resumo da classificação, destacando o que ficou de fora."""
    print(f"--- {titulo} ---")
    for tipo in ("numericas", "categoricas", "datas"):
        print(f"  {tipo:<12}: {len(grupos[tipo])}")

    nao_classificadas = [c for c in grupos["outras"] if c not in COLUNAS_CHAVE]
    print(f"  {'outras':<12}: {len(grupos['outras'])} ({len(nao_classificadas)} fora das chaves)")
    if nao_classificadas:
        print(f"  ATENCAO - colunas sem sufixo NPL que serao descartadas: {nao_classificadas}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Geração de expressões de agregação
# MAGIC
# MAGIC Três decisões de design que corrigem a versão anterior:
# MAGIC
# MAGIC 1. **`variance` foi removida.** É o quadrado do `stddev` — correlação 1 por construção,
# MAGIC    só inflava o conjunto e a matriz de multicolinearidade da etapa 03.
# MAGIC 2. **Janelas via `F.when` e não via filtro.** Todas as janelas são calculadas na mesma
# MAGIC    passada sobre os dados, sem re-scan nem joins adicionais.
# MAGIC 3. **Janelas usam um conjunto reduzido de métricas.** O histórico completo recebe o
# MAGIC    conjunto inteiro; as janelas recebem só o que carrega sinal, para não multiplicar
# MAGIC    a largura da tabela por 4.

# COMMAND ----------

# Tipos Spark aceitos como numéricos para agregação
TIPOS_NUMERICOS = ("double", "int", "bigint", "long", "float", "decimal", "smallint", "tinyint")


def _expr_numericas(coluna: str, prefixo: str, cond=None, sufixo: str = "") -> list:
    """Agregações de uma coluna numérica. `cond` restringe à janela temporal."""
    alvo = F.col(coluna) if cond is None else F.when(cond, F.col(coluna))

    if sufixo:
        # Janela: subconjunto informativo (posição, extremo e volume)
        return [
            F.mean(alvo).alias(f"{prefixo}_{coluna}_mean{sufixo}"),
            F.max(alvo).alias(f"{prefixo}_{coluna}_max{sufixo}"),
            F.sum(alvo).alias(f"{prefixo}_{coluna}_sum{sufixo}"),
        ]

    # Histórico completo: conjunto cheio, sem variance
    return [
        F.mean(alvo).alias(f"{prefixo}_{coluna}_mean"),
        F.max(alvo).alias(f"{prefixo}_{coluna}_max"),
        F.min(alvo).alias(f"{prefixo}_{coluna}_min"),
        F.stddev(alvo).alias(f"{prefixo}_{coluna}_stddev"),
        F.sum(alvo).alias(f"{prefixo}_{coluna}_sum"),
        F.expr(f"percentile_approx({coluna}, 0.5)").alias(f"{prefixo}_{coluna}_median"),
    ]


def _expr_categoricas(coluna: str, prefixo: str, cond=None, sufixo: str = "") -> list:
    """
    Agregações de uma coluna categórica.

    Reintroduz as três famílias que geraram o maior IV na V1 e que a versão
    anterior da V2 não produzia: comprimento da string, moda e cardinalidade.
    """
    alvo = F.col(coluna) if cond is None else F.when(cond, F.col(coluna))

    exprs = [
        F.countDistinct(alvo).alias(f"{prefixo}_{coluna}_num_categorias{sufixo}"),
        F.max(F.length(alvo)).alias(f"{prefixo}_{coluna}_max_num_letras{sufixo}"),
        F.min(F.length(alvo)).alias(f"{prefixo}_{coluna}_min_num_letras{sufixo}"),
        F.mode(alvo).alias(f"{prefixo}_{coluna}_moda{sufixo}"),
    ]
    return exprs


def _expr_datas(coluna: str, prefixo: str, tem_referencia: bool, cond=None, sufixo: str = "") -> list:
    """
    Agregações de uma coluna de data.

    `amplitude` continua sendo a distância interna (max - min). A novidade é o
    `diff`, que mede a distância entre o evento mais recente e a data de decisão —
    a família `diff_*` aparece entre os maiores IV da V1.
    """
    alvo = F.col(coluna) if cond is None else F.when(cond, F.col(coluna))

    exprs = [
        F.max(alvo).alias(f"{prefixo}_{coluna}_latest{sufixo}"),
        F.min(alvo).alias(f"{prefixo}_{coluna}_less{sufixo}"),
        F.datediff(F.max(alvo), F.min(alvo)).alias(f"{prefixo}_{coluna}_amplitude{sufixo}"),
    ]

    if tem_referencia:
        exprs.extend([
            F.datediff(F.max(F.col("date_decision")), F.max(alvo)).alias(
                f"{prefixo}_{coluna}_diff_recente{sufixo}"
            ),
            F.datediff(F.max(F.col("date_decision")), F.min(alvo)).alias(
                f"{prefixo}_{coluna}_diff_antigo{sufixo}"
            ),
        ])

    return exprs


def construir_expressoes(
    df: DataFrame,
    grupos: Dict[str, List[str]],
    prefixo: str,
    data_ancora: Optional[str] = None,
    tem_referencia: bool = False,
    janelas: Optional[List[int]] = None,
) -> list:
    """
    Monta a lista completa de expressões de agregação para um groupBy.

    Gera, em uma única passada:
      - contagem de registros do grupo (histórico e por janela)
      - métricas de numéricas, categóricas e datas no histórico completo
      - o subconjunto reduzido para cada janela retrospectiva
    """
    tipos_reais = dict(df.dtypes)
    janelas = janelas if janelas is not None else []
    exprs = [F.count(F.lit(1)).alias(f"{prefixo}_total_registros")]

    # ---- histórico completo ----
    for coluna in grupos["numericas"]:
        if tipos_reais.get(coluna) in TIPOS_NUMERICOS:
            exprs.extend(_expr_numericas(coluna, prefixo))

    for coluna in grupos["categoricas"]:
        exprs.extend(_expr_categoricas(coluna, prefixo))

    for coluna in grupos["datas"]:
        exprs.extend(_expr_datas(coluna, prefixo, tem_referencia))

    # ---- janelas retrospectivas ----
    # Só fazem sentido com uma âncora de evento e uma data de referência.
    if data_ancora and tem_referencia:
        for n in janelas:
            sufixo = f"_{n}M"
            cond = (
                F.col(data_ancora).isNotNull()
                & (F.col(data_ancora) <= F.col("date_decision"))
                & (F.col(data_ancora) >= F.add_months(F.col("date_decision"), -n))
            )

            exprs.append(
                F.sum(F.when(cond, 1).otherwise(0)).alias(f"{prefixo}_total_registros{sufixo}")
            )

            for coluna in grupos["numericas"]:
                if tipos_reais.get(coluna) in TIPOS_NUMERICOS:
                    exprs.extend(_expr_numericas(coluna, prefixo, cond, sufixo))

            for coluna in grupos["categoricas"]:
                exprs.extend(_expr_categoricas(coluna, prefixo, cond, sufixo))

    return exprs

# COMMAND ----------

# MAGIC %md
# MAGIC ## Estágio 2 — agregação das agregações (Nível 2)
# MAGIC
# MAGIC A versão anterior aplicava as 6 mesmas agregações sobre **todas** as colunas do
# MAGIC estágio 1, produzindo combinações sem significado estatístico: soma de desvios-padrão,
# MAGIC desvio-padrão de medianas, média de variâncias.
# MAGIC
# MAGIC Aqui a métrica do estágio 2 é escolhida pelo que a coluna do estágio 1 representa.

# COMMAND ----------

def _metricas_estagio2(nome_coluna: str) -> List[str]:
    """
    Decide quais agregações fazem sentido no segundo estágio, pelo tipo da métrica
    produzida no primeiro.
    """
    # Contagens e volumes: somar entre os subgrupos, e o maior subgrupo
    if nome_coluna.endswith(("_total_registros", "_num_categorias", "_sum")):
        return ["sum", "max"]

    # Dispersão intra-subgrupo: só a média é interpretável
    if nome_coluna.endswith(("_stddev",)):
        return ["avg"]

    # Comprimento de string: extremos
    if nome_coluna.endswith(("_max_num_letras", "_min_num_letras")):
        return ["max", "min"]

    # Datas: extremos temporais
    if nome_coluna.endswith(("_latest", "_less")):
        return ["max", "min"]

    if nome_coluna.endswith(("_amplitude", "_diff_recente", "_diff_antigo")):
        return ["max", "avg"]

    # Moda de subgrupo: a moda das modas
    if nome_coluna.endswith("_moda"):
        return ["mode"]

    # Posição (mean, max, min, median): posição e extremos entre subgrupos
    return ["avg", "max", "min"]


_MAPA_FUNCOES = {
    "avg": (F.mean, "avg"),
    "max": (F.max, "max"),
    "min": (F.min, "min"),
    "sum": (F.sum, "sum"),
    "mode": (F.mode, "moda"),
}


def construir_expressoes_estagio2(colunas_estagio1: List[str]) -> list:
    """Monta as expressões do segundo estágio, podadas por tipo de métrica."""
    exprs = []
    for coluna in colunas_estagio1:
        if coluna in COLUNAS_CHAVE:
            continue
        for metrica in _metricas_estagio2(coluna):
            funcao, rotulo = _MAPA_FUNCOES[metrica]
            exprs.append(funcao(F.col(coluna)).alias(f"{coluna}_{rotulo}_hist"))
    return exprs

# COMMAND ----------

# MAGIC %md
# MAGIC ## Orquestração

# COMMAND ----------

def carregar_base(spark) -> DataFrame:
    """Base central: fornece `date_decision`, a referência temporal das janelas."""
    return spark.read.parquet(f"{PATH_RAW}/train_base.parquet").select("case_id", "date_decision")


def agregar_nivel_1(
    df: DataFrame,
    chave: str,
    base: Optional[DataFrame] = None,
    janelas: Optional[List[int]] = None,
) -> DataFrame:
    """
    Agrega uma tabela de Nível 1 para a granularidade de `case_id`.

    Quando `base` é fornecida e a tabela tem âncora temporal, também produz as
    janelas retrospectivas de 1, 3 e 6 meses.
    """
    config = CONFIG_TABELAS[chave]
    prefixo = config["prefixo"]
    data_ancora = config["data_ancora"]

    tem_referencia = base is not None and data_ancora is not None
    if tem_referencia:
        df = df.join(base, on="case_id", how="inner")

    grupos = mapear_colunas_npl(df.columns, modo="bruto")
    relatar_grupos(grupos, f"{chave} (bruto)")

    df = normalizar_datas(df, grupos["datas"])

    exprs = construir_expressoes(
        df,
        grupos,
        prefixo,
        data_ancora=data_ancora,
        tem_referencia=tem_referencia,
        janelas=janelas if janelas is not None else JANELAS_MESES,
    )

    agregado = df.groupBy("case_id").agg(*exprs)

    # Estado mais recente do cliente: a linha de num_group1 == 0.
    # O prefixo vem da config, o que elimina a classe de bug em que um notebook
    # rotulava suas colunas com o prefixo de outra tabela.
    if "num_group1" in df.columns:
        recente = df.filter(F.col("num_group1") == 0).select(
            "case_id",
            *[
                F.col(c).alias(f"{prefixo}_{c}_current")
                for c in grupos["numericas"] + grupos["categoricas"]
            ],
        )
        agregado = agregado.join(recente, on="case_id", how="left")

    return agregado


def agregar_nivel_2(
    df: DataFrame,
    chave: str,
    base: Optional[DataFrame] = None,
    janelas: Optional[List[int]] = None,
) -> DataFrame:
    """
    Agrega uma tabela de Nível 2 em dois estágios:
      1. (case_id, num_group1) — consolida os subgrupos
      2. (case_id)             — consolida os grupos, com métricas podadas
    """
    config = CONFIG_TABELAS[chave]
    prefixo = config["prefixo"]
    data_ancora = config["data_ancora"]

    tem_referencia = base is not None and data_ancora is not None
    if tem_referencia:
        df = df.join(base, on="case_id", how="inner")

    grupos = mapear_colunas_npl(df.columns, modo="bruto")
    relatar_grupos(grupos, f"{chave} (bruto)")

    df = normalizar_datas(df, grupos["datas"])

    # --- Estágio 1 ---
    exprs1 = construir_expressoes(
        df,
        grupos,
        prefixo,
        data_ancora=data_ancora,
        tem_referencia=tem_referencia,
        janelas=janelas if janelas is not None else JANELAS_MESES,
    )
    nivel_1 = df.groupBy("case_id", "num_group1").agg(*exprs1)

    # --- Estágio 2 ---
    colunas_estagio1 = [c for c in nivel_1.columns if c not in ("case_id", "num_group1")]
    exprs2 = construir_expressoes_estagio2(colunas_estagio1)
    nivel_0 = nivel_1.groupBy("case_id").agg(*exprs2)

    return nivel_0


def gravar(df: DataFrame, chave: str, mostrar_resumo: bool = True) -> str:
    """Grava o resultado em Delta e devolve o caminho."""
    config = CONFIG_TABELAS[chave]
    caminho = f"{PATH_PROCESSED}/{config['saida']}"

    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(caminho)

    if mostrar_resumo:
        print(f"Gravado em: {caminho}")
        print(f"Colunas: {len(df.columns)}")

    return caminho


def processar_tabela(spark, chave: str, janelas: Optional[List[int]] = None) -> DataFrame:
    """
    Ponto de entrada único: lê a origem, agrega conforme o nível e grava.

    Um notebook da etapa 01 se resume a chamar esta função.
    """
    config = CONFIG_TABELAS[chave]
    origem = f"{PATH_RAW}/{config['origem']}"

    print(f"=== {chave} (nivel {config['nivel']}) ===")
    print(f"Lendo: {origem}")

    df = spark.read.parquet(origem)
    base = carregar_base(spark)

    if config["nivel"] == 0:
        # Já está na granularidade de case_id: nada a agregar.
        # Só renomeia as features com o prefixo da tabela, para manter a
        # rastreabilidade da origem no nome da coluna.
        grupos = mapear_colunas_npl(df.columns, modo="bruto")
        relatar_grupos(grupos, f"{chave} (bruto)")
        resultado = df.select(
            "case_id",
            *[
                F.col(c).alias(f"{config['prefixo']}_{c}")
                for c in df.columns
                if c != "case_id"
            ],
        )
    elif config["nivel"] == 1:
        resultado = agregar_nivel_1(df, chave, base, janelas)
    else:
        resultado = agregar_nivel_2(df, chave, base, janelas)

    gravar(resultado, chave)
    return resultado

# COMMAND ----------

# MAGIC %md
# MAGIC ## Perfilamento (Data Profile)
# MAGIC
# MAGIC Versões otimizadas das funções que estavam duplicadas nos 16 notebooks.
# MAGIC
# MAGIC A mudança de performance mais relevante está em `perfil_categoricas`: a versão
# MAGIC anterior fazia um `groupBy().orderBy().limit(1).collect()` **por coluna** para achar a
# MAGIC moda — dezenas de jobs sequenciais em tabelas largas. Aqui a moda sai de `F.mode()`
# MAGIC na mesma agregação das demais métricas, em uma passada só.

# COMMAND ----------

def perfil_numericas(df: DataFrame, colunas: List[str], total_linhas: Optional[int] = None) -> DataFrame:
    """Perfil estatístico de colunas numéricas, em uma única passada."""
    if not colunas:
        return df.sparkSession.createDataFrame([], "coluna string")

    total_linhas = total_linhas if total_linhas is not None else df.count()

    exprs = []
    for c in colunas:
        exprs.extend([
            F.count(F.col(c)).alias(f"{c}__count"),
            F.mean(F.col(c)).alias(f"{c}__mean"),
            F.stddev(F.col(c)).alias(f"{c}__stddev"),
            F.min(F.col(c)).alias(f"{c}__min"),
            F.max(F.col(c)).alias(f"{c}__max"),
            F.expr(f"percentile_approx({c}, array(0.05,0.10,0.25,0.50,0.75,0.90,0.95), 10000)").alias(f"{c}__perc"),
            F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(f"{c}__nulls"),
        ])

    linha = df.agg(*exprs).collect()[0].asDict()

    resultados = []
    for c in colunas:
        p5, p10, q1, mediana, q3, p90, p95 = linha[f"{c}__perc"]
        iqr = (q3 - q1) if (q3 is not None and q1 is not None) else None
        nulos = linha[f"{c}__nulls"]
        perc_nulos = (nulos / total_linhas) * 100 if total_linhas else None
        media = linha[f"{c}__mean"]
        desvio = linha[f"{c}__stddev"]

        # Indicadores de elegibilidade do TCC (seção 3.5)
        coef_variacao = (desvio / media) if (media not in (None, 0) and desvio is not None) else None
        tem_variabilidade = bool(coef_variacao is not None and abs(coef_variacao) > 0.1)
        poucos_nulos = bool(perc_nulos is not None and perc_nulos <= 5)

        resultados.append((
            c,
            linha[f"{c}__count"], media, desvio,
            linha[f"{c}__min"], linha[f"{c}__max"],
            p5, p10, q1, mediana, q3, p90, p95, iqr,
            (q1 - 1.5 * iqr) if iqr is not None else None,
            (q3 + 1.5 * iqr) if iqr is not None else None,
            nulos, perc_nulos,
            coef_variacao, tem_variabilidade, poucos_nulos,
            "Eleita" if (tem_variabilidade and poucos_nulos) else "Nao Eleita",
        ))

    schema = [
        "coluna", "contagem", "media", "desvio", "min", "max",
        "p5", "p10", "q1", "mediana", "q3", "p90", "p95", "iqr",
        "lim_inf", "lim_sup", "nulos", "perc_nulos",
        "coef_variacao", "variabilidade", "poucos_nulos", "variavel_eleita",
    ]
    return df.sparkSession.createDataFrame(resultados, schema)


def perfil_categoricas(df: DataFrame, colunas: List[str], total_linhas: Optional[int] = None) -> DataFrame:
    """Perfil de colunas categóricas — moda calculada na mesma passada."""
    if not colunas:
        return df.sparkSession.createDataFrame([], "coluna string")

    total_linhas = total_linhas if total_linhas is not None else df.count()

    exprs = []
    for c in colunas:
        exprs.extend([
            F.count(F.col(c)).alias(f"{c}__count"),
            F.countDistinct(F.col(c)).alias(f"{c}__distintos"),
            F.min(F.length(F.col(c))).alias(f"{c}__min_len"),
            F.max(F.length(F.col(c))).alias(f"{c}__max_len"),
            F.mode(F.col(c)).alias(f"{c}__moda"),
            F.sum(F.when(F.col(c).isNull() | (F.col(c) == ""), 1).otherwise(0)).alias(f"{c}__nulls"),
        ])

    linha = df.agg(*exprs).collect()[0].asDict()

    resultados = []
    for c in colunas:
        nulos = linha[f"{c}__nulls"]
        min_len, max_len = linha[f"{c}__min_len"], linha[f"{c}__max_len"]
        resultados.append((
            c,
            linha[f"{c}__count"],
            linha[f"{c}__distintos"],
            str(linha[f"{c}__moda"]),
            min_len, max_len,
            1 if (min_len is not None and min_len == max_len) else 0,
            nulos,
            (nulos / total_linhas) * 100 if total_linhas else None,
        ))

    schema = [
        "coluna", "contagem", "distintos", "moda",
        "min_tamanho", "max_tamanho", "constante", "nulos", "perc_nulos",
    ]
    return df.sparkSession.createDataFrame(resultados, schema)


def perfil_datas(df: DataFrame, colunas: List[str], total_linhas: Optional[int] = None) -> DataFrame:
    """Perfil de colunas de data, em uma única passada."""
    if not colunas:
        return df.sparkSession.createDataFrame([], "coluna string")

    total_linhas = total_linhas if total_linhas is not None else df.count()

    exprs = []
    for c in colunas:
        exprs.extend([
            F.count(F.col(c)).alias(f"{c}__count"),
            F.countDistinct(F.col(c)).alias(f"{c}__distintos"),
            F.min(F.col(c)).alias(f"{c}__min"),
            F.max(F.col(c)).alias(f"{c}__max"),
            F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(f"{c}__nulls"),
        ])

    linha = df.agg(*exprs).collect()[0].asDict()

    resultados = []
    for c in colunas:
        d_min, d_max = linha[f"{c}__min"], linha[f"{c}__max"]
        nulos = linha[f"{c}__nulls"]

        # A subtração só é válida entre objetos date. Se a coluna ainda chegou
        # aqui como string (parquet bruto sem normalizar_datas), degrada para None
        # em vez de estourar TypeError.
        amplitude = (d_max - d_min).days if hasattr(d_max, "toordinal") and d_min else None

        resultados.append((
            c,
            linha[f"{c}__count"],
            linha[f"{c}__distintos"],
            str(d_min) if d_min is not None else None,
            str(d_max) if d_max is not None else None,
            amplitude,
            nulos,
            (nulos / total_linhas) * 100 if total_linhas else None,
        ))

    schema = (
        "coluna string, contagem long, distintos long, data_min string, "
        "data_max string, amplitude_dias long, nulos long, perc_nulos double"
    )
    return df.sparkSession.createDataFrame(resultados, schema)


def perfil_completo(df: DataFrame, modo: str = "bruto") -> Dict[str, DataFrame]:
    """
    Roda os três perfis sobre um DataFrame com um único `count()` compartilhado —
    a versão anterior fazia um full scan por função.

    Nota: não usar `.cache()`/`.persist()` aqui. O projeto roda em compute
    serverless (`DATABRICKS_SERVERLESS_COMPUTE_ID=auto`), onde o Spark Connect
    rejeita PERSIST TABLE com `NOT_SUPPORTED_WITH_SERVERLESS`.
    """
    grupos = mapear_colunas_npl(df.columns, modo=modo)
    relatar_grupos(grupos, "Perfil")

    df = normalizar_datas(df, grupos["datas"])
    total = df.count()

    return {
        "numericas": perfil_numericas(df, grupos["numericas"], total),
        "categoricas": perfil_categoricas(df, grupos["categoricas"], total),
        "datas": perfil_datas(df, grupos["datas"], total),
    }

# COMMAND ----------

print("Biblioteca de agregacoes carregada.")
print(f"Tabelas configuradas: {len(CONFIG_TABELAS)}")
print(f"Janelas retrospectivas: {JANELAS_MESES} meses")
