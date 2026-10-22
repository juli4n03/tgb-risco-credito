"""
Constrói `v3/notebooks/20261022_modelagem_yggdrasil.ipynb` com nbformat (regra do kit: notebook nasce por código).

    ~/.claude-local/venvs/data-science/Scripts/python v3/notebooks/_construtores/construir_modelagem_yggdrasil.py
"""

from pathlib import Path

import nbformat as nbf

DESTINO = Path(__file__).resolve().parents[1] / "20261022_modelagem_yggdrasil.ipynb"

MD_TOPO = """# V3 · Fase 3.2 — scorecard de comitê, ratings e régua com o Yggdrasil (skill `data-science`)

> ~1,5 mi casos (DES + OOS ≈ 1,07 mi no `ModelSegmenter`, holdout ≈ 455 mil), dado materializado em parquet local (saída da
> fase 3.1), saída local → **pandas/Yggdrasil** porque o motor da skill é pandas no driver; Polars só na leitura. | artefato: notebook

**Escopo (decisão de 22/10/2026):** os boostings não são retreinados — os da V2 (XGBoost e LightGBM monotônicos, CatBoost, EBM)
continuam sendo os desafiantes e entram aqui só como comparação, pelas PDs gravadas. A V3 usa o Yggdrasil no que a V2 não tem:
scorecard com seleção de comitê (VIF, backward, sinal e p-valor), **ratings** com teste entre faixas vizinhas, **backtest por safra**,
calibração com IC de Jeffreys, **motivos** por cliente, **régua em SQL** validada contra o `predict`, e uma **árvore de segmentação**.

Contrato das amostras da skill: `DES` (treino e cortes) e `OOT` de validação (a OOS de 2019 da V2) entram no `ModelSegmenter`,
nessa ordem; o `HOLDOUT` (o OOT de 2020 da V2) fica fora e só é pontuado no fim. O número que vai para o texto é o do holdout.

Ensaio: com `TGB_V3_ENSAIO=1` o notebook roda na amostra da V2 (15% DES, 30% OOS e OOT)."""

CELULAS = [
    ("## 1. Imports", r'''import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

RAIZ = Path.cwd().resolve().parents[1]          # o notebook roda em v3/notebooks
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "v2" / "Projeto_V2" / "pipeline"))
from v3.lib import kit

VERSOES = kit.confere()
import mlflow
import tcc_metricas as tm                         # bootstrap pareado e Hosmer-Lemeshow da V2 (testados)
from yggdrasil.credit_risk.model import ModelSegmenter
from yggdrasil.credit_risk.tree import TreeSegmenter
from yggdrasil.metrics import (bootstrap_metrics_ci, calibration_slope_intercept, classification_metrics,
                               reliability_table, shift_significance)'''),

    ("## 2. Constantes", r'''ENSAIO = os.environ.get("TGB_V3_ENSAIO") == "1"
ARQ_BASE = RAIZ / "v3" / "dados" / "amostra_v2_yggdrasil.parquet" if ENSAIO else kit.DIR_DADOS / "fase_3_1" / "base_candidatas.parquet"
ARQ_CANDIDATAS = kit.DIR_DADOS / "fase_3_1" / "candidatas.json"     # lista final da 3.1 (vazamento e redundância resolvidos)
DIR_SAIDA = kit.DIR_DADOS / ("fase_3_2_ensaio" if ENSAIO else "fase_3_2")
DIR_DOC = RAIZ / "v3" / "documentacao" / "fase_3_2"

METADADOS = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "periodo", "particao", "safra"]
AMOSTRA_SKILL = {"DES": "DES", "OOS": "OOT", "OOT": "HOLDOUT"}   # particao da V2 -> amostra da skill
PDS_V2 = {"pd_scorecard": "V2 · scorecard (@champion)", "pd_xgboost_mono": "V2 · XGBoost monotônico (@challenger)",
          "pd_xgboost": "V2 · XGBoost sem restrição", "pd_lightgbm_mono": "V2 · LightGBM monotônico",
          "pd_catboost": "V2 · CatBoost", "pd_ebm": "V2 · EBM"}
ECONOMICAS = ["st__credamount_770A", "st__annuity_780A", "st__pmtnum_254L", "st__eir_270L", "st__credtype_322L"]
ETAPAS_REDUNDANCIA = ["vif", "backward"]   # exigem um modelo ajustado: rodam numa 2ª seleção, sobre as variáveis do 1º ajuste
VIF_MAX, P_MAX, KS_MIN = 5.0, 0.05, 0.30
SEMENTE = 20261022
os.environ["MLFLOW_TRACKING_URI"] = (DIR_SAIDA / "mlruns").as_uri()'''),

    ("## 3. Funções auxiliares", r'''def avalia(nome: str, y: np.ndarray, risco: np.ndarray) -> dict:
    """Discriminação no holdout com IC por bootstrap (yggdrasil.metrics espera valor alto = mais risco)."""
    m = classification_metrics(y, risco)
    ic = bootstrap_metrics_ci(y, risco, metrics=("auc", "ks"), seed=SEMENTE)
    return {"modelo": nome, "n": int(len(y)), "maus": int(y.sum()), "auc": m["auc"], "gini": m["gini"], "ks": m["ks"],
            "auc_ic": [ic[0]["ic_low"], ic[0]["ic_high"]], "ks_ic": [ic[1]["ic_low"], ic[1]["ic_high"]]}


def calibracao(y: np.ndarray, pd_: np.ndarray) -> dict:
    slope, intercepto = calibration_slope_intercept(y, pd_)
    hl = tm.hosmer_lemeshow(pl.DataFrame({"pd": pd_, "target": y}))
    return {"pd_media": float(pd_.mean()), "taxa_maus": float(y.mean()), "slope": slope, "intercepto": intercepto,
            "hl_estatistica": hl["hl"], "hl_p_valor": hl["p_valor"]}


def registros(df: pd.DataFrame) -> list:
    return json.loads(df.to_json(orient="records", force_ascii=False, date_format="iso"))'''),

    ("## 4. Extração e modelos", r'''inicio, tempos = time.time(), {}
lf_base = pl.scan_parquet(ARQ_BASE)
colunas = lf_base.collect_schema().names()
if ENSAIO:   # todas as variáveis da amostra (já passaram pela etapa 5 do funil da V2)
    VARIAVEIS = [c for c in colunas if c not in METADADOS and not c.startswith(("pd_", "score_", "faixa_"))]
else:
    VARIAVEIS = json.loads(ARQ_CANDIDATAS.read_text(encoding="utf-8"))["candidatas"]
pds_presentes = [p for p in PDS_V2 if p in colunas]
economicas = [c for c in ECONOMICAS if c in colunas]

df_base = (
    lf_base
    .with_columns(pl.col("particao").replace_strict(AMOSTRA_SKILL).alias("amostra"),
                  pl.format("{}-{}", (pl.col("MONTH") // 100).cast(pl.String), (pl.col("MONTH") % 100).cast(pl.String).str.zfill(2)).alias("safra"))
    .select("case_id", "date_decision", "MONTH", "safra", "periodo", "amostra", "target",
            *dict.fromkeys(VARIAVEIS + economicas), *pds_presentes)
    .sort("case_id")
    .collect()
    .to_pandas()
)
df_base["date_decision"] = pd.to_datetime(df_base["date_decision"])
df_treino = df_base[df_base["amostra"].isin(["DES", "OOT"])].sort_values("amostra", key=lambda s: s.map({"DES": 0, "OOT": 1}), kind="stable")
df_holdout = df_base[df_base["amostra"] == "HOLDOUT"].copy()
COLS_SEG = ["case_id", "date_decision", "safra", "target", "amostra"] + VARIAVEIS
y_h = df_holdout["target"].to_numpy()
tempos["extracao_min"] = round((time.time() - inicio) / 60, 1)

# 4.1 Scorecard de comitê: seleção padrão da skill -> 1º ajuste -> VIF e backward -> ajuste -> sinal e p-valor
t0 = time.time()
seg_sc = ModelSegmenter(df_treino[COLS_SEG], target="target", sample_col="amostra", ref_sample="DES", date_col="date_decision",
                        features=VARIAVEIS, random_state=SEMENTE, verbose=False)
selecao_base_sc = seg_sc.select_features()          # missing → constante → categóricas → iv → psi → monotonia → correlação
seg_sc.fit(algorithm="logistica", transform="woe")
selecao_sc = seg_sc.select_features(steps=ETAPAS_REDUNDANCIA, features=list(seg_sc.model_features),
                                    vif_exclui=True, max_vif=VIF_MAX, backward_criterion="parsimony")
seg_sc.fit(algorithm="logistica", transform="woe", features=list(selecao_sc.selecionadas) + list(selecao_sc.revisar))
# WoE = ln(%bons/%maus): todo coeficiente precisa ser NEGATIVO; positivo = sinal invertido pela colinearidade.
removidas_sinal_p = []
while True:
    coefs = seg_sc.model_coefficients(use_labels=False)
    por_var = coefs.groupby("variavel").agg(coef=("coef", "max"), p_valor=("p_valor", "max"))
    if (por_var["coef"] > 0).any():
        pior, motivo = por_var["coef"].idxmax(), "coeficiente positivo"
    elif (por_var["p_valor"] > P_MAX).any():
        pior, motivo = por_var["p_valor"].idxmax(), f"p-valor > {P_MAX}"
    else:
        break
    removidas_sinal_p.append({"variavel": pior, "motivo": motivo, "coef": float(por_var.loc[pior, "coef"]),
                              "p_valor": float(por_var.loc[pior, "p_valor"])})
    seg_sc.fit(algorithm="logistica", transform="woe", features=[f for f in seg_sc.model_features if f != pior])
seg_sc.build_ratings(method="quantil", n_ratings="auto")
vars_sc = list(seg_sc.model_features)
tempos["scorecard_min"] = round((time.time() - t0) / 60, 1)

# 4.2 Árvore de segmentação: régua de política explicável com as variáveis do scorecard
t0 = time.time()
arvore = TreeSegmenter(df_treino[COLS_SEG], target="target", sample_col="amostra", ref_sample="DES", date_col="date_decision",
                       min_leaf_rows=max(500, int(0.01 * (df_treino["amostra"] == "DES").sum())), verbose=False)
arvore.fit_auto(features=vars_sc, max_depth=3, min_iv=0.02, verbose=False)
tempos["arvore_min"] = round((time.time() - t0) / 60, 1)

# 4.3 Holdout: V3 com motivos; V2 pelas PDs gravadas; mesmas linhas, IC por bootstrap, comparação pareada
pred_h = seg_sc.predict(df_holdout[COLS_SEG], col_value="pd", col_reasons="motivo")
risco_v3 = -pred_h["score"].to_numpy()             # score do Yggdrasil: maior = MENOS risco
# PD individual do cliente: score = 1000·(1 − p). O col_value="pd" do predict é a PD do RATING (taxa da faixa em DES), uma por faixa:
# serve como escala mestre, não para comparar calibração com a V2 (que usa a PD de cada cliente). (apontamento do agente revisor)
pd_v3 = 1 - pred_h["score"].to_numpy() / 1000
holdout = [avalia("V3 · scorecard WoE (Yggdrasil)", y_h, risco_v3)] + [avalia(PDS_V2[p], y_h, df_holdout[p].to_numpy()) for p in pds_presentes]
calib = {"V3 · scorecard WoE (Yggdrasil)": calibracao(y_h, pd_v3)}
calib.update({PDS_V2[p]: calibracao(y_h, df_holdout[p].to_numpy()) for p in pds_presentes})
por_periodo = []
for per in ("OOT_A", "OOT_B"):
    m = (df_holdout["periodo"] == per).to_numpy()
    por_periodo.append({"modelo": "V3 · scorecard WoE (Yggdrasil)", "periodo": per, **classification_metrics(y_h[m], pd_v3[m])})
    por_periodo += [{"modelo": PDS_V2[p], "periodo": per, **classification_metrics(y_h[m], df_holdout[p].to_numpy()[m])} for p in pds_presentes]
comparacao = []                                    # dif_gini = Gini(V3) − Gini(modelo da V2), IC pareado
for p in pds_presentes:
    d = tm.bootstrap_diferenca(pl.DataFrame({"v2": df_holdout[p].to_numpy(), "v3": risco_v3, "target": y_h}), "v2", "v3", n=200, seed=SEMENTE)
    comparacao.append({"v3": "V3 · scorecard WoE (Yggdrasil)", "contra": PDS_V2[p], **d})
val = df_treino[df_treino["amostra"] == "OOT"]
degradacao = shift_significance(val["target"].to_numpy(), -seg_sc.predict(val[COLS_SEG])["score"].to_numpy(), y_h, risco_v3,
                                metric="auc", seed=SEMENTE)

# 4.4 Régua em SQL: a skill manda comparar o SQL com seg.predict nas mesmas linhas
sql_scorecard, sql_regua, sql_arvore = seg_sc.logit_sql(table="base"), seg_sc.to_sql(table="base"), arvore.to_sql(table="base")
DIR_SAIDA.mkdir(parents=True, exist_ok=True)
for nome, sql in (("scorecard_logit.sql", sql_scorecard), ("scorecard_regua.sql", sql_regua), ("arvore.sql", sql_arvore)):
    (DIR_DOC / nome).parent.mkdir(parents=True, exist_ok=True)
    (DIR_DOC / nome).write_text(sql, encoding="utf-8")
amostra_sql = df_holdout.sample(n=min(20_000, len(df_holdout)), random_state=SEMENTE)
try:
    df_sql = pl.SQLContext(base=pl.from_pandas(amostra_sql[COLS_SEG])).execute(sql_scorecard, eager=True)
    df_sql = pl.SQLContext(base=df_sql).execute(sql_regua, eager=True).to_pandas()
    pred_amostra = seg_sc.predict(amostra_sql[COLS_SEG])
    dif_sql = float(np.max(np.abs(df_sql["score"].to_numpy() - pred_amostra["score"].to_numpy())))
    rating_igual_sql = float(np.mean(df_sql["rating"].astype(str).to_numpy() == pred_amostra["rating"].astype(str).to_numpy()))
    erro_sql = None
except Exception as erro:
    dif_sql, rating_igual_sql, erro_sql = None, None, f"{type(erro).__name__}: {str(erro)[:300]}"

# 4.5 Persistência e MLflow (a skill manda conferir que o artefato existe no run)
seg_sc.save(str(DIR_SAIDA / "scorecard"))
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
seg_sc.log_to_mlflow(experiment="tgb_v3_fase_3_2", run_name="scorecard_woe" + ("_ensaio" if ENSAIO else ""), verbose=False)
run = mlflow.search_runs(experiment_names=["tgb_v3_fase_3_2"], order_by=["start_time DESC"], max_results=1).iloc[0]
artefatos_mlflow = [a.path for a in mlflow.MlflowClient().list_artifacts(run["run_id"])]
erro_log_mlflow = run.get("tags.model_log_error")

# 4.6 Holdout pontuado para a fase 3.3: PD e rating da V3, PDs da V2 e as variáveis do contrato
holdout_pontuado = df_holdout[["case_id", "safra", "periodo", "target", *economicas, *pds_presentes]].copy()
holdout_pontuado["pd_v3_scorecard"] = pd_v3                              # PD individual
holdout_pontuado["pd_rating_v3_scorecard"] = pred_h["pd"].to_numpy()      # escala mestre (PD do rating em DES)
holdout_pontuado["score_v3_scorecard"] = pred_h["score"].to_numpy()
holdout_pontuado["rating_v3_scorecard"] = pred_h["rating"].astype(str).to_numpy()
holdout_pontuado["motivo_1"] = pred_h["motivo_1"].astype(str).to_numpy()
pl.from_pandas(holdout_pontuado).write_parquet(DIR_SAIDA / "holdout_pontuado.parquet")

coefs_finais = seg_sc.model_coefficients(use_labels=False)
resultados = {
    "ensaio": ENSAIO, "versoes": VERSOES, "amostras": df_base["amostra"].value_counts().to_dict(), "n_candidatas": len(VARIAVEIS),
    "tempos": tempos, "minutos_total": round((time.time() - inicio) / 60, 1),
    "selecao": {"funil_base": registros(selecao_base_sc.funil), "tabela_base": registros(selecao_base_sc.tabela),
                "funil_redundancia": registros(selecao_sc.funil), "tabela_redundancia": registros(selecao_sc.tabela),
                "removidas_sinal_p": removidas_sinal_p, "finais": vars_sc},
    "coeficientes": registros(coefs_finais), "intercepto": coefs_finais.attrs.get("intercept"),
    "vif": registros(seg_sc.vif_table()),
    "faixas": {v: registros(seg_sc.variable_table(v, sample="DES")) for v in vars_sc},
    "metricas_treino": registros(seg_sc.metrics()),
    "hosmer_lemeshow_validacao": {k: float(v) for k, v in seg_sc.hosmer_lemeshow(sample="OOT").items() if k != "table"},
    "ratings": registros(seg_sc.rating_table()), "ratings_vizinhos": registros(seg_sc.adjacent_rating_tests()),
    "backtest": registros(seg_sc.backtest(time_col="safra")), "psi_rating_safra": registros(seg_sc.rating_psi_by_safra(time_col="safra")),
    "arvore": {"metricas": registros(arvore.metrics()), "psi_safra": registros(arvore.psi_by_safra(time_col="safra"))},
    "holdout": holdout, "holdout_periodo": por_periodo, "calibracao_holdout": calib, "comparacao_v2": comparacao,
    "confiabilidade_holdout": registros(reliability_table(y_h, pd_v3)),
    "degradacao_validacao_holdout": degradacao,
    "ratings_holdout": registros(holdout_pontuado.groupby("rating_v3_scorecard", as_index=False)
                                 .agg(n=("target", "size"), maus=("target", "sum"), pd_media=("pd_v3_scorecard", "mean"),
                                      pd_rating=("pd_rating_v3_scorecard", "first"))),
    "motivos_holdout": pred_h["motivo_1"].value_counts().head(15).to_dict(),
    "sql": {"diferenca_max_score": dif_sql, "rating_igual": rating_igual_sql, "erro": erro_sql, "linhas_testadas": len(amostra_sql)},
    "mlflow": {"run_id": run["run_id"], "artefatos": artefatos_mlflow, "erro_log": erro_log_mlflow},
}
DIR_DOC.mkdir(parents=True, exist_ok=True)
(DIR_DOC / ("resultados_ensaio.json" if ENSAIO else "resultados.json")).write_text(
    json.dumps(resultados, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
pd.DataFrame(holdout)[["modelo", "auc", "gini", "ks"]]'''),

    ("## 5. Validações", r'''gini_val = float(seg_sc.metrics().set_index("amostra").loc["OOT", "gini"])
assert df_base["case_id"].is_unique, "grão quebrado: case_id repetido"
assert df_base["amostra"].notna().all(), "partição sem mapeamento para a amostra da skill"
assert set(df_treino["amostra"].unique()) == {"DES", "OOT"} and (df_holdout["amostra"] == "HOLDOUT").all(), "holdout vazou para o treino"
assert df_treino["amostra"].iloc[0] == "DES", "DES precisa vir antes do OOT (o OOT interno é a primeira amostra ≠ DES)"
assert all(r["auc"] > 0.5 for r in holdout), "AUC < 0,5: direção do score trocada"
assert holdout[0]["ks"] > KS_MIN, "KS do scorecard no holdout abaixo do mínimo"
assert gini_val - holdout[0]["gini"] < 0.05, "Gini da validação otimista frente ao holdout"
assert len(vars_sc) >= 5, "scorecard com poucas variáveis: conferir a seleção"
assert (coefs_finais["coef"] < 0).all(), "scorecard com coeficiente de WoE positivo (sinal invertido)"
assert (coefs_finais["p_valor"] <= P_MAX).all(), "scorecard com variável não significativa"
assert erro_sql is None and dif_sql < 1e-6 and rating_igual_sql == 1.0, f"SQL exportado diverge do predict: {erro_sql or (dif_sql, rating_igual_sql)}"
assert "modelo" in artefatos_mlflow and erro_log_mlflow is None, f"MLflow sem o artefato do modelo: {erro_log_mlflow}"
assert np.allclose(holdout_pontuado.groupby("rating_v3_scorecard")["pd_rating_v3_scorecard"].nunique(), 1), "PD do rating deveria ser única por rating"
assert holdout_pontuado["pd_v3_scorecard"].nunique() > 10 * holdout_pontuado["rating_v3_scorecard"].nunique(), "PD individual com poucos valores: é a do rating?"
assert holdout_pontuado["case_id"].is_unique and len(holdout_pontuado) == len(df_holdout), "holdout pontuado mudou o grão"
# Hosmer-Lemeshow no holdout: registrado, não exigido (com 455 mil casos e mudança de nível entre OOT_A e OOT_B, falha por construção)
print({n: round(c["hl_p_valor"], 4) for n, c in calib.items()})'''),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "data-science", "display_name": "data-science (Yggdrasil)", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(MD_TOPO)]
    for titulo, codigo in CELULAS:
        nb.cells += [nbf.v4.new_markdown_cell(titulo), nbf.v4.new_code_cell(codigo)]
    nbf.write(nb, DESTINO)
    print(f"gravado {DESTINO}")


if __name__ == "__main__":
    main()
