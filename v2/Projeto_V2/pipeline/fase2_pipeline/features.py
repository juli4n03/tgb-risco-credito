"""
Pipeline declarativo da Fase 2 (Lakeflow Spark Declarative Pipelines).

Datasets publicados:
    workspace.tcc_silver.features_<conjunto>   uma materialized view por conjunto (15), 1 linha por case_id
    workspace.tcc_gold.base_features           spine + LEFT JOIN de todos os conjuntos + flags de presença
    workspace.tcc_ml.dicionario_features       uma linha por feature: origem, estatística, janela, descrição

As regras de cada coluna vêm de `tcc_ml.contrato_colunas` (task 05_contrato_features, calculada em DES)
e o motor está em `features_lib.py`. Aqui só se declara o grafo.
"""

import sys

from pyspark import pipelines as dp
from pyspark.sql import functions as F

sys.path.insert(0, spark.conf.get("tcc.raiz"))   # pasta Projeto_V2/pipeline sincronizada pelo bundle

import features_lib as lib  # noqa: E402
import tcc_config as cfg  # noqa: E402

CAT = spark.conf.get("tcc.catalogo", cfg.CATALOGO)
PRE = spark.conf.get("tcc.prefixo_schema", cfg.PREFIXO_SCHEMA)
NOMES = {
    "spine": cfg.tabela("silver", "spine", CAT, PRE),
    "bronze": lambda fonte: cfg.tabela("bronze", fonte, CAT, PRE),
}

# Lido uma vez, na montagem do grafo: decisões por coluna e descrições do dicionário do Kaggle.
CONTRATO = {(r["fonte"], r["coluna"]): r.asDict()
            for r in spark.read.table(cfg.tabela("ml", "contrato_colunas", CAT, PRE)).collect()}
DESCRICOES = cfg.carregar_dicionario()


def declarar(nome: str):
    destino = cfg.tabela("silver", f"features_{nome}", CAT, PRE)
    conjunto = cfg.CONJUNTOS_FEATURES[nome]

    @dp.materialized_view(
        name=destino,
        comment=f"TCC V2 - features point-in-time do conjunto '{nome}' (fontes: {', '.join(cfg.fontes_do_conjunto(nome))}); "
                f"1 linha por case_id, só eventos anteriores à date_decision",
        cluster_by=["case_id"],
    )
    @dp.expect_or_fail("case_id_nao_nulo", "case_id IS NOT NULL")
    def _features():
        df, _ = lib.construir(spark, nome, CONTRATO, NOMES, DESCRICOES)
        return df

    return _features


for _nome in cfg.CONJUNTOS_FEATURES:
    declarar(_nome)


@dp.materialized_view(
    name=cfg.tabela("gold", "base_features", CAT, PRE),
    comment="TCC V2 - base de modelagem: spine (1 linha por case_id, partição DES/OOS/OOT) + todas as features "
            "point-in-time + flags tem__<conjunto>",
    cluster_by=["case_id"],
)
@dp.expect_or_fail("case_id_nao_nulo", "case_id IS NOT NULL")
@dp.expect_or_fail("particao_valida", "particao IN ('DES', 'OOS', 'OOT')")
def base_features():
    base = spark.read.table(NOMES["spine"])
    flags = []
    for nome in cfg.CONJUNTOS_FEATURES:
        flag = f"tem__{nome}"
        f = spark.read.table(cfg.tabela("silver", f"features_{nome}", CAT, PRE)).withColumn(flag, F.lit(1))
        base = base.join(f, "case_id", "left")
        flags.append(flag)
    return base.fillna(0, subset=flags)


@dp.materialized_view(
    name=cfg.tabela("ml", "dicionario_features", CAT, PRE),
    comment="TCC V2 - dicionário das features da Fase 2: conjunto, fonte, coluna de origem, estatística, janela",
)
def dicionario_features():
    linhas = []
    for nome in cfg.CONJUNTOS_FEATURES:
        _, metas = lib.construir(spark, nome, CONTRATO, NOMES, DESCRICOES)   # só monta o plano, não executa
        linhas += metas
    linhas += [{"feature": f"tem__{n}", "conjunto": n, "fonte": None, "coluna_origem": None,
                "estatistica": "presença", "janela": None, "tipo_feature": "flag",
                "descricao": f"1 se o caso tem registro no conjunto '{n}'"} for n in cfg.CONJUNTOS_FEATURES]
    campos = ["feature", "conjunto", "fonte", "coluna_origem", "estatistica", "janela", "tipo_feature", "descricao"]
    return spark.createDataFrame([tuple(l.get(c) for c in campos) for l in linhas],
                                 ", ".join(f"{c} STRING" for c in campos))
