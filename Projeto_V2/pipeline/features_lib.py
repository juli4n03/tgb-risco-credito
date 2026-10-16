"""
Motor das features point-in-time da Fase 2.

`construir(spark, conjunto, contrato, nomes)` devolve `(DataFrame, metadados)`:
- o DataFrame tem uma linha por `case_id` e as features do conjunto;
- os metadados descrevem cada feature (origem, estatística, janela), viram `tcc_ml.dicionario_features`.

Regras (todas medidas no perfil da Fase 1):
1. Limpeza: código de desconhecido (`a55475b1`) e datas sentinela viram nulo; datas de consulta saem.
2. Corte temporal: registro com âncora >= `date_decision` sai (com `ancora_fim_mes`, o mês precisa ter
   terminado antes da decisão). Registro sem âncora fica no histórico, mas não entra em janela.
3. Datas de evento >= `date_decision` viram nulo coluna a coluna; datas planejadas viram "dias até".
4. Agregações determinísticas: nada de `first()` ou moda com empate; "mais recente" usa `max_by` pela âncora.
"""

from typing import Dict, List, Tuple

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

import tcc_config as cfg

CHAVES = {"case_id", "num_group1", "num_group2", "date_decision", "__ancora"}
TIPOS_NUMERICOS = {"double", "float", "bigint", "int", "smallint", "tinyint"}

Contrato = Dict[Tuple[str, str], dict]   # (fonte, coluna) -> linha de tcc_ml.contrato_colunas
Exprs = List[Tuple[Column, dict]]


def _meta(conjunto, fonte, nome, coluna=None, estatistica=None, janela=None, tipo="numerica", descricao=None):
    return {"feature": nome, "conjunto": conjunto, "fonte": fonte, "coluna_origem": coluna,
            "estatistica": estatistica, "janela": janela, "tipo_feature": tipo, "descricao": descricao}


# ---------------------------------------------------------------------------
# Preparação
# ---------------------------------------------------------------------------

def limpar(df: DataFrame, fonte: str) -> DataFrame:
    """Sentinelas -> nulo; colunas de metadado (datas de consulta) saem."""
    metadado = set(cfg.COLUNAS_METADADO.get(fonte, []))
    cols = []
    for c, t in df.dtypes:
        if c in metadado:
            continue
        col = F.col(f"`{c}`")
        if t == "string":
            col = F.when(col == cfg.DESCONHECIDO, F.lit(None)).otherwise(col)
        elif t == "date":
            fora = (col < F.lit(cfg.DATA_MIN_VALIDA).cast("date")) | (col > F.lit(cfg.DATA_MAX_VALIDA).cast("date"))
            col = F.when(fora, F.lit(None)).otherwise(col)
        elif t in ("double", "float"):
            # NaN != null no Spark (não é IS NULL e passa em comparações); padroniza como nulo
            col = F.nanvl(col, F.lit(None).cast(t))
        cols.append(col.alias(c))
    return df.select(*cols)


def _ler_fiscal(spark, conjunto: dict, nomes: dict) -> DataFrame:
    """Padroniza as fontes fiscais em (valor, empregador, data) e empilha."""
    partes = []
    for p in conjunto["partes"]:
        df = limpar(spark.read.table(nomes["bronze"](p["fonte"])), p["fonte"])
        partes.append(df.select(
            "case_id",
            F.col(p["valor"]).cast("double").alias("valor_fiscal_A"),
            F.col(p["empregador"]).alias("empregador_fiscal_M"),
            (F.col(p["data"]) if p["data"] else F.lit(None).cast("date")).alias("data_fiscal_D"),
        ))
    out = partes[0]
    for p in partes[1:]:
        out = out.unionByName(p)
    return out


def preparar(spark, nome: str, conjunto: dict, nomes: dict) -> Tuple[DataFrame, str, bool]:
    """Lê a(s) fonte(s), limpa, junta a date_decision, define a âncora e aplica o corte temporal."""
    spine = spark.read.table(nomes["spine"]).select("case_id", "date_decision")
    if conjunto["tipo"] == "fiscal":
        fonte = "fiscal"
        df = _ler_fiscal(spark, conjunto, nomes).withColumn("__ancora", F.col("data_fiscal_D"))
    else:
        fonte = conjunto["fonte"]
        df = limpar(spark.read.table(nomes["bronze"](fonte)), fonte)
        if "ancora" in conjunto:
            df = df.withColumn("__ancora", F.col(conjunto["ancora"]))
        elif "ancora_expr" in conjunto:
            df = df.withColumn("__ancora", F.expr(conjunto["ancora_expr"]))
        elif "ancora_pai" in conjunto:
            pai = conjunto["ancora_pai"]
            datas_pai = (spark.read.table(nomes["bronze"](pai["fonte"]))
                         .groupBy("case_id", "num_group1").agg(F.max(pai["coluna"]).alias("__ancora")))
            df = df.join(datas_pai, ["case_id", "num_group1"], "left")
    tem_ancora = "__ancora" in df.columns

    df = df.join(spine, "case_id", "inner")
    if tem_ancora:
        if conjunto.get("ancora_fim_mes"):
            antes = F.add_months(F.col("__ancora"), 1) <= F.col("date_decision")
        else:
            antes = F.col("__ancora") < F.col("date_decision")
        df = df.where(F.col("__ancora").isNull() | antes)

    # Datas de evento posteriores (ou iguais) à decisão viram nulo, coluna a coluna.
    planejadas = set(cfg.DATAS_PLANEJADAS.get(fonte, []))
    for c, t in df.dtypes:
        if t == "date" and c not in CHAVES and c not in planejadas:
            df = df.withColumn(c, F.when(F.col(c) < F.col("date_decision"), F.col(c)))
    return df, fonte, tem_ancora


def _colunas(df: DataFrame, fonte: str, conjunto: dict, contrato: Contrato) -> Dict[str, List[str]]:
    # A coluna da âncora já vira "dias desde o último/primeiro registro": não entra de novo como data.
    excluir = set(conjunto.get("excluir", [])) | {conjunto.get("ancora"), "data_fiscal_D"}
    grupos = {"numerica": [], "categorica": [], "alta_card": [], "booleana": [], "data": [], "data_planejada": []}
    planejadas = set(cfg.DATAS_PLANEJADAS.get(fonte, []))
    for c, t in df.dtypes:
        if c in CHAVES or c in excluir:
            continue
        info = contrato.get((fonte, c), {})
        if info.get("acao") == "descartar":
            continue
        if t == "date":
            grupos["data_planejada" if c in planejadas else "data"].append(c)
        elif t == "boolean":
            grupos["booleana"].append(c)
        elif t == "string":
            alta = info.get("motivo") == "alta_cardinalidade" or c == "empregador_fiscal_M"
            grupos["alta_card" if alta else "categorica"].append(c)
        elif t in TIPOS_NUMERICOS or t.startswith("decimal"):
            grupos["numerica"].append(c)
    return grupos


# ---------------------------------------------------------------------------
# Expressões
# ---------------------------------------------------------------------------

def _exprs_historico(nome, fonte, p, g, contrato, tem_ancora, janelas, tem_grupos, descricoes, colunas_df=()) -> Exprs:
    E: Exprs = []
    m = lambda f, **k: _meta(nome, fonte, f, **k)  # noqa: E731
    d = descricoes.get

    f = cfg.nome_feature(p, "n_registros")
    E.append((F.count(F.lit(1)).alias(f), m(f, estatistica="contagem", descricao="Registros anteriores à decisão")))
    if tem_grupos:
        f = cfg.nome_feature(p, "n_grupos")
        E.append((F.countDistinct("num_group1").alias(f), m(f, estatistica="distintos", descricao="Itens distintos (num_group1)")))
    if tem_ancora:
        for est, agg, txt in (("dias_desde_ultimo", F.max, "mais recente"), ("dias_desde_primeiro", F.min, "mais antigo")):
            f = cfg.nome_feature(p, est)
            E.append((F.datediff(F.max("date_decision"), agg("__ancora")).alias(f),
                      m(f, estatistica=est, descricao=f"Dias entre o registro {txt} e a decisão")))

    for c in g["numerica"]:
        stats = [("min", F.min), ("max", F.max), ("media", F.avg)] + ([("soma", F.sum)] if c.endswith("A") else [])
        for est, agg in stats:
            f = cfg.nome_feature(p, c, est)
            E.append((agg(F.col(c)).cast("double").alias(f), m(f, coluna=c, estatistica=est, descricao=d(c))))

    for c in g["booleana"]:
        f = cfg.nome_feature(p, c, "pct_true")
        E.append((F.avg(F.col(c).cast("int")).alias(f), m(f, coluna=c, estatistica="pct_true", descricao=d(c))))

    for c in g["categorica"] + g["alta_card"]:
        f = cfg.nome_feature(p, c, "n_distintos")
        E.append((F.countDistinct(c).alias(f), m(f, coluna=c, estatistica="distintos", descricao=d(c))))
    for c in g["categorica"]:
        usados = set()
        for k, v in enumerate(contrato.get((fonte, c), {}).get("top_valores") or [], start=1):
            # Valores sem letras ASCII (ex.: em cirílico em credit_bureau_b_1) ou que colidem
            # viram nome posicional; o valor original fica no dicionário de features.
            s = cfg.slug(v)
            if s == "vazio" or s in usados or not any(ch.isalpha() for ch in s):
                s = f"cat{k}" if not s.isdigit() or s in usados else s
            usados.add(s)
            f = cfg.nome_feature(p, c, "n_" + s)
            E.append((F.sum(F.when(F.col(c) == v, 1).otherwise(0)).alias(f),
                      m(f, coluna=c, estatistica=f"contagem de '{v}'", descricao=d(c))))
        if tem_ancora:
            # desempate determinístico: mesma data de âncora -> maior num_group1 (e num_group2)
            ordem = F.struct("__ancora", *[k for k in ("num_group1", "num_group2") if k in colunas_df])
            f = cfg.nome_feature(p, c, "recente")
            E.append((F.max_by(F.col(c), ordem).alias(f),
                      m(f, coluna=c, estatistica="valor do registro mais recente", tipo="categorica", descricao=d(c))))

    for c in g["data"]:
        for est, agg in (("dias_desde_recente", F.max), ("dias_desde_antigo", F.min)):
            f = cfg.nome_feature(p, c, est)
            E.append((F.datediff(F.max("date_decision"), agg(c)).alias(f), m(f, coluna=c, estatistica=est, descricao=d(c))))
    for c in g["data_planejada"]:
        for est, agg in (("dias_ate_min", F.min), ("dias_ate_max", F.max)):
            f = cfg.nome_feature(p, c, est)
            E.append((agg(F.datediff(F.col(c), F.col("date_decision"))).alias(f),
                      m(f, coluna=c, estatistica=est, descricao=d(c))))

    if tem_ancora and janelas:
        for n in cfg.JANELAS_MESES:
            dentro = F.col("__ancora") >= F.add_months(F.col("date_decision"), -n)
            jn = f"{n}m"
            f = cfg.nome_feature(p, "n_registros", jn)
            E.append((F.sum(F.when(dentro, 1).otherwise(0)).alias(f),
                      m(f, estatistica="contagem", janela=jn, descricao=f"Registros nos {n} meses antes da decisão")))
            for c in g["numerica"]:
                if c.endswith("A"):
                    f = cfg.nome_feature(p, c, "soma", jn)
                    E.append((F.sum(F.when(dentro, F.col(c))).cast("double").alias(f),
                              m(f, coluna=c, estatistica="soma", janela=jn, descricao=d(c))))
                elif c.endswith("P"):
                    f = cfg.nome_feature(p, c, "max", jn)
                    E.append((F.max(F.when(dentro, F.col(c))).cast("double").alias(f),
                              m(f, coluna=c, estatistica="max", janela=jn, descricao=d(c))))
    return E


def _exprs_caso(nome, fonte, p, g, descricoes) -> Exprs:
    """Uma linha por caso: colunas tratadas, sem agregação."""
    E: Exprs = []
    m = lambda f, **k: _meta(nome, fonte, f, **k)  # noqa: E731
    d = descricoes.get
    for c in g["numerica"]:
        f = cfg.nome_feature(p, c)
        E.append((F.col(c).cast("double").alias(f), m(f, coluna=c, estatistica="valor", descricao=d(c))))
    for c in g["booleana"]:
        f = cfg.nome_feature(p, c)
        E.append((F.col(c).cast("int").alias(f), m(f, coluna=c, estatistica="valor (0/1)", descricao=d(c))))
    for c in g["categorica"]:
        f = cfg.nome_feature(p, c)
        E.append((F.col(c).alias(f), m(f, coluna=c, estatistica="valor", tipo="categorica", descricao=d(c))))
    for c in g["data"]:
        f = cfg.nome_feature(p, c, "dias_desde")
        E.append((F.datediff(F.col("date_decision"), F.col(c)).alias(f), m(f, coluna=c, estatistica="dias_desde", descricao=d(c))))
    for c in g["data_planejada"]:
        f = cfg.nome_feature(p, c, "dias_ate")
        E.append((F.datediff(F.col(c), F.col("date_decision")).alias(f), m(f, coluna=c, estatistica="dias_ate", descricao=d(c))))
    return E


# ---------------------------------------------------------------------------
# Ponto de entrada
# ---------------------------------------------------------------------------

def construir(spark, nome: str, contrato: Contrato, nomes: dict, descricoes: Dict[str, str]):
    conjunto = cfg.CONJUNTOS_FEATURES[nome]
    p = conjunto["prefixo"]
    df, fonte, tem_ancora = preparar(spark, nome, conjunto, nomes)
    g = _colunas(df, fonte, conjunto, contrato)
    tipo = conjunto["tipo"]

    if tipo in ("historico", "fiscal"):
        exprs = _exprs_historico(nome, fonte, p, g, contrato, tem_ancora, conjunto.get("janelas", True),
                                 "num_group1" in df.columns and tipo == "historico", descricoes, df.columns)
        out = df.groupBy("case_id").agg(*[e for e, _ in exprs])
    elif tipo == "caso":
        exprs = _exprs_caso(nome, fonte, p, g, descricoes)
        out = df.select("case_id", *[e for e, _ in exprs])
    elif tipo == "pessoa":
        # Requerente: linha num_group1 = 0 (DS-34). Demais pessoas viram contagens.
        exprs = _exprs_caso(nome, fonte, p, g, descricoes)
        requerente = df.where(F.col("num_group1") == 0).select("case_id", *[e for e, _ in exprs])
        n1, n2 = cfg.nome_feature(p, "n_pessoas"), cfg.nome_feature(p, "n_relacionados")
        contagens = df.groupBy("case_id").agg(
            F.count(F.lit(1)).alias(n1), F.sum(F.when(F.col("num_group1") > 0, 1).otherwise(0)).alias(n2))
        out = contagens.join(requerente, "case_id", "left")
        exprs = exprs + [(None, _meta(nome, fonte, n1, estatistica="contagem", descricao="Pessoas ligadas ao pedido")),
                         (None, _meta(nome, fonte, n2, estatistica="contagem", descricao="Pessoas além do requerente"))]
    else:
        raise ValueError(f"tipo desconhecido: {tipo}")
    return out, [m for _, m in exprs]
