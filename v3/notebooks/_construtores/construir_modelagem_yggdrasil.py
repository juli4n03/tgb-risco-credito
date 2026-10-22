"""
Constrói `v3/notebooks/20261022_modelagem_yggdrasil.ipynb` com nbformat (regra do kit: notebook nasce por código).

    ~/.claude-local/venvs/data-science/Scripts/python v3/notebooks/_construtores/construir_modelagem_yggdrasil.py
"""

from pathlib import Path

import nbformat as nbf

DESTINO = Path(__file__).resolve().parents[1] / "20261022_modelagem_yggdrasil.ipynb"

MD_TOPO = """# V3 · Fase 3.2 — modelagem com o Yggdrasil (skill `data-science`)

> ~1,5 mi casos (DES + OOS ≈ 1,07 mi no `ModelSegmenter`, holdout ≈ 455 mil), dado materializado em parquet local (exportação
> da fase 3.1), saída local → **pandas/Yggdrasil** porque o motor da skill é pandas no driver; Polars só na leitura. | artefato: notebook

Contrato das amostras da skill: `DES` (treino e cortes) e `OOT` de validação (a OOS de 2019 da V2) entram no `ModelSegmenter`,
nessa ordem; o `HOLDOUT` (o OOT de 2020 da V2) fica fora e só é pontuado no fim. O número que vai para o texto é o do holdout.

Modelos: **scorecard WoE** (logística, candidato a champion), **LightGBM** e **XGBoost** monotônicos com tuning Optuna em validação
cruzada temporal com penalidade de estabilidade, e uma **árvore de segmentação** (régua de política explicável). Os modelos da V2
são avaliados nas mesmas linhas do holdout.

Ensaio: com `TGB_V3_ENSAIO=1` o notebook roda na amostra da V2 (15% DES, 30% OOS e OOT), com menos tentativas de Optuna."""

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
import data_profiler as dp
import mlflow
import tcc_metricas as tm                         # bootstrap pareado e Hosmer-Lemeshow da V2 (testados)
import yggdrasil
from yggdrasil.credit_risk.model import ModelSegmenter
from yggdrasil.credit_risk.tree import TreeSegmenter
from yggdrasil.metrics import (bootstrap_metrics_ci, calibration_slope_intercept, classification_metrics,
                               reliability_table, shift_significance)'''),

    ("## 2. Constantes", r'''ENSAIO = os.environ.get("TGB_V3_ENSAIO") == "1"
DIR_DADOS = RAIZ / "v3" / "dados"
ARQ_BASE = DIR_DADOS / "amostra_v2_yggdrasil.parquet" if ENSAIO else DIR_DADOS / "fase_3_1" / "base_candidatas" / "*.parquet"
ARQ_CANDIDATAS = DIR_DADOS / "fase_3_1" / "candidatas.json"    # lista final da 3.1 (vazamento e redundância resolvidos)
DIR_SAIDA = DIR_DADOS / ("fase_3_2_ensaio" if ENSAIO else "fase_3_2")
DIR_DOC = RAIZ / "v3" / "documentacao" / "fase_3_2"

METADADOS = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "periodo", "particao", "safra"]
AMOSTRA_SKILL = {"DES": "DES", "OOS": "OOT", "OOT": "HOLDOUT"}   # particao da V2 -> amostra da skill
PDS_V2 = {"pd_scorecard": "V2 · scorecard (@champion)", "pd_xgboost_mono": "V2 · XGBoost monotônico (@challenger)",
          "pd_xgboost": "V2 · XGBoost sem restrição", "pd_lightgbm_mono": "V2 · LightGBM monotônico"}
ETAPAS_BOOSTING = ["missing", "constante", "categoricas", "iv", "psi"]   # sem monotonia/correlação: são exigências do scorecard
# Scorecard de comitê: o default da skill + VIF (exclui > VIF_MAX) + backward por parcimônia; depois, sinal e p-valor
ETAPAS_REDUNDANCIA = ["vif", "backward"]   # exigem um modelo ajustado: rodam numa 2ª seleção, sobre as variáveis do 1º ajuste
VIF_MAX, P_MAX = 5.0, 0.05

N_TRIALS = 6 if ENSAIO else 40
CV = 3 if ENSAIO else 4
PENALIDADE_ESTABILIDADE = 1.0
KS_MIN = 0.30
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

    ("## 4. Extração e modelos", r'''inicio = time.time()
tempos = {}
lf_base = pl.scan_parquet(ARQ_BASE)
colunas = lf_base.collect_schema().names()
if ARQ_CANDIDATAS.exists() and not ENSAIO:
    VARIAVEIS = json.loads(ARQ_CANDIDATAS.read_text(encoding="utf-8"))["candidatas"]
else:   # ensaio: todas as variáveis da amostra (já passaram pela etapa 5 do funil da V2)
    VARIAVEIS = [c for c in colunas if c not in METADADOS and not c.startswith("pd_") and not c.startswith("score_") and c != "faixa_scorecard"]
pds_presentes = [p for p in PDS_V2 if p in colunas]

df_base = (
    lf_base
    .with_columns(pl.col("particao").replace_strict(AMOSTRA_SKILL).alias("amostra"),
                  pl.format("{}-{}", (pl.col("MONTH") // 100).cast(pl.String), (pl.col("MONTH") % 100).cast(pl.String).str.zfill(2)).alias("safra"))
    .select("case_id", "date_decision", "MONTH", "safra", "periodo", "amostra", "target", *VARIAVEIS, *pds_presentes)
    .sort("case_id")
    .collect()
    .to_pandas()
)
df_base["date_decision"] = pd.to_datetime(df_base["date_decision"])
ordem = df_base["amostra"].map({"DES": 0, "OOT": 1, "HOLDOUT": 2})
df_treino = df_base[df_base["amostra"].isin(["DES", "OOT"])].sort_values("amostra", key=lambda s: s.map({"DES": 0, "OOT": 1}), kind="stable")
df_holdout = df_base[df_base["amostra"] == "HOLDOUT"].copy()
# Variável sem nenhum registro em alguma safra de DES sai antes do modelo. Além de ser instável, ela quebra a CV temporal do
# Yggdrasil 0.0.22: o vetor de monotonicidade é montado com as colunas da base inteira, e o imputador de uma dobra que não tem
# a variável descarta a coluna -> "monotone_constraints.size() != num_total_features" e a dobra é pulada em silêncio.
cobertura_safra = df_treino[df_treino["amostra"] == "DES"].groupby("safra")[VARIAVEIS].count()
SEM_COBERTURA = sorted(c for c in VARIAVEIS if cobertura_safra[c].min() == 0)
VARIAVEIS = [c for c in VARIAVEIS if c not in SEM_COBERTURA]
COLS_SEG = ["case_id", "date_decision", "safra", "target", "amostra"] + VARIAVEIS
y_h = df_holdout["target"].to_numpy()

# Categóricas nos boostings entram em WoE (skill data-profiler: cortes ajustados só em DES e reaplicados com aplicar_woe).
# Com one-hot, uma categoria ausente nas safras da 1ª dobra temporal encolhe o desenho e desalinha o vetor posicional de
# monotonicidade do Yggdrasil (mesmo "[Fatal] monotone_constraints.size()" do LightGBM; no XGBoost a dobra cai calada).
CATEGORICAS = [c for c in VARIAVEIS if df_base[c].dtype == object or str(df_base[c].dtype) in ("string", "category")]
pp_cat = dp.poder_preditivo(pl.from_pandas(df_treino.loc[df_treino["amostra"] == "DES", CATEGORICAS + ["target"]]), "target",
                            colunas=CATEGORICAS, config=dp.PoderPreditivoConfig(seed=SEMENTE))
df_woe_cat = pp_cat.aplicar_woe(pl.from_pandas(df_base[CATEGORICAS]), colunas=CATEGORICAS).to_pandas()
for c in CATEGORICAS:
    df_base[f"{c}_woe"] = df_woe_cat[f"{c}_woe"].to_numpy()
df_treino = df_base.loc[df_treino.index]
df_holdout = df_base.loc[df_holdout.index]
VARIAVEIS_BOOST = [c for c in VARIAVEIS if c not in CATEGORICAS] + [f"{c}_woe" for c in CATEGORICAS]
COLS_BOOST = ["case_id", "date_decision", "safra", "target", "amostra"] + VARIAVEIS_BOOST
tempos["extracao_min"] = round((time.time() - inicio) / 60, 1)

# 4.1 Scorecard WoE: seleção completa da skill (missing → constante → categóricas → iv → psi → monotonia → correlação)
t0 = time.time()
seg_sc = ModelSegmenter(df_treino[COLS_SEG], target="target", sample_col="amostra", ref_sample="DES", date_col="date_decision",
                        features=VARIAVEIS, random_state=SEMENTE, verbose=False)
selecao_base_sc = seg_sc.select_features()                       # default da skill
seg_sc.fit(algorithm="logistica", transform="woe")
selecao_sc = seg_sc.select_features(steps=ETAPAS_REDUNDANCIA, features=list(seg_sc.model_features),
                                    vif_exclui=True, max_vif=VIF_MAX, backward_criterion="parsimony")
seg_sc.fit(algorithm="logistica", transform="woe", features=list(selecao_sc.selecionadas) + list(selecao_sc.revisar))
# WoE = ln(%bons/%maus): todo coeficiente precisa ser NEGATIVO; positivo = sinal invertido pela colinearidade.
# Sai primeiro a de maior coeficiente positivo, depois a de maior p-valor acima de P_MAX; reajusta a cada passo.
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
tempos["scorecard_min"] = round((time.time() - t0) / 60, 1)

# 4.2 Boostings monotônicos: seleção sem as etapas de scorecard, tuning em CV temporal com penalidade de estabilidade
segs_boost, selecoes_boost, alinhamento_dobras = {}, {}, {}
for algoritmo in ("lightgbm", "xgboost"):
    t0 = time.time()
    seg = ModelSegmenter(df_treino[COLS_BOOST], target="target", sample_col="amostra", ref_sample="DES", date_col="date_decision",
                         features=VARIAVEIS_BOOST, random_state=SEMENTE, verbose=False)
    selecoes_boost[algoritmo] = seg.select_features(steps=ETAPAS_BOOSTING)
    # mesmas dobras temporais do tune_optuna: o desenho de cada dobra precisa ter o tamanho do vetor de monotonicidade
    feats = list(selecoes_boost[algoritmo].selecionadas) + list(selecoes_boost[algoritmo].revisar)
    base_fit = df_treino[COLS_BOOST]
    largura = lambda X: len(seg._build_raw_preprocessor(feats).fit(X[feats]).get_feature_names_out())  # noqa: E731
    safras = np.sort(base_fit["date_decision"].dropna().unique())
    grupos = [g for g in np.array_split(safras, CV) if len(g)]
    alinhamento_dobras[algoritmo] = {"total": largura(base_fit),
                                     "dobras": [largura(base_fit[base_fit["date_decision"].isin(np.concatenate(grupos[:i]))])
                                                for i in range(1, len(grupos))]}
    seg.tune_optuna(algorithm=algoritmo, n_trials=N_TRIALS, transform="raw", cv=CV, time_aware=True,
                    stability_penalty=PENALIDADE_ESTABILIDADE, monotone="auto", random_state=SEMENTE)
    seg.build_ratings(method="quantil", n_ratings="auto")
    segs_boost[algoritmo] = seg
    tempos[f"{algoritmo}_min"] = round((time.time() - t0) / 60, 1)

# 4.3 Árvore de segmentação: régua de política com as variáveis do scorecard
t0 = time.time()
vars_sc = list(seg_sc.model_features)
arvore = TreeSegmenter(df_treino[COLS_SEG], target="target", sample_col="amostra", ref_sample="DES", date_col="date_decision",
                       min_leaf_rows=max(500, int(0.01 * (df_treino["amostra"] == "DES").sum())), verbose=False)
arvore.fit_auto(features=vars_sc, max_depth=3, min_iv=0.02, verbose=False)
tempos["arvore_min"] = round((time.time() - t0) / 60, 1)

# 4.4 Holdout: pontuação com motivos, discriminação com IC, calibração, comparação pareada com a V2
modelos = {"V3 · scorecard WoE": seg_sc, "V3 · LightGBM monotônico": segs_boost["lightgbm"], "V3 · XGBoost monotônico": segs_boost["xgboost"]}
colunas_modelo = {"V3 · scorecard WoE": COLS_SEG, "V3 · LightGBM monotônico": COLS_BOOST, "V3 · XGBoost monotônico": COLS_BOOST}
pred_holdout, resultados_holdout, calib_holdout, por_periodo = {}, [], {}, []
for nome, seg in modelos.items():
    pred = seg.predict(df_holdout[colunas_modelo[nome]], col_value="pd", col_reasons="motivo")
    pred_holdout[nome] = pred
    risco = -pred["score"].to_numpy()                # score do Yggdrasil: maior = MENOS risco
    resultados_holdout.append(avalia(nome, y_h, risco))
    calib_holdout[nome] = calibracao(y_h, pred["pd"].to_numpy())
    for per in ("OOT_A", "OOT_B"):
        m = (df_holdout["periodo"] == per).to_numpy()
        por_periodo.append({"modelo": nome, "periodo": per, **classification_metrics(y_h[m], risco[m])})
for p in pds_presentes:
    resultados_holdout.append(avalia(PDS_V2[p], y_h, df_holdout[p].to_numpy()))
    calib_holdout[PDS_V2[p]] = calibracao(y_h, df_holdout[p].to_numpy())
    for per in ("OOT_A", "OOT_B"):
        m = (df_holdout["periodo"] == per).to_numpy()
        por_periodo.append({"modelo": PDS_V2[p], "periodo": per, **classification_metrics(y_h[m], df_holdout[p].to_numpy()[m])})

ref_v2 = df_holdout["pd_scorecard"].to_numpy() if "pd_scorecard" in pds_presentes else None
comparacao_v2 = []
for nome, pred in pred_holdout.items():
    if ref_v2 is not None:
        # dif_gini = Gini(V3) − Gini(V2 scorecard), IC pareado (as duas notas nos mesmos casos reamostrados)
        df_par = pl.DataFrame({"v2": ref_v2, "v3": -pred["score"].to_numpy(), "target": y_h})
        d = tm.bootstrap_diferenca(df_par, "v2", "v3", n=200, seed=SEMENTE)
        comparacao_v2.append({"modelo": nome, "contra": PDS_V2["pd_scorecard"], **d})

# degradação validação → holdout (mesmo modelo, populações diferentes): shift_significance da skill
degradacao = []
for nome, seg in modelos.items():
    val = df_treino[df_treino["amostra"] == "OOT"]
    risco_val = -seg.predict(val[colunas_modelo[nome]])["score"].to_numpy()
    s = shift_significance(val["target"].to_numpy(), risco_val, y_h, -pred_holdout[nome]["score"].to_numpy(), metric="auc", seed=SEMENTE)
    degradacao.append({"modelo": nome, **s})

# 4.5 Régua em SQL: a skill manda comparar o SQL com seg.predict nas mesmas linhas
sql_scorecard = seg_sc.logit_sql(table="base")
sql_regua = seg_sc.to_sql(table="base")
sql_arvore = arvore.to_sql(table="base")
DIR_SAIDA.mkdir(parents=True, exist_ok=True)
for nome, sql in (("scorecard_logit.sql", sql_scorecard), ("scorecard_regua.sql", sql_regua), ("arvore.sql", sql_arvore)):
    (DIR_SAIDA / nome).write_text(sql, encoding="utf-8")
amostra_sql = df_holdout.sample(n=min(20_000, len(df_holdout)), random_state=SEMENTE)
try:   # logit_sql dá logit/probabilidade/score a partir das colunas cruas; a régua (to_sql) transforma score em rating
    df_sql = pl.SQLContext(base=pl.from_pandas(amostra_sql[COLS_SEG])).execute(sql_scorecard, eager=True)
    df_sql = pl.SQLContext(base=df_sql).execute(sql_regua, eager=True).to_pandas()
    pred_amostra = seg_sc.predict(amostra_sql[COLS_SEG])
    dif_sql = float(np.max(np.abs(df_sql["score"].to_numpy() - pred_amostra["score"].to_numpy())))
    rating_igual_sql = float(np.mean(df_sql["rating"].astype(str).to_numpy() == pred_amostra["rating"].astype(str).to_numpy()))
    erro_sql = None
except Exception as erro:                            # dialeto do SQL gerado pode não rodar no Polars
    dif_sql, rating_igual_sql, erro_sql = None, None, f"{type(erro).__name__}: {str(erro)[:300]}"

# 4.6 Persistência e MLflow (a skill manda conferir que o artefato existe no run)
seg_sc.save(str(DIR_SAIDA / "scorecard"))
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
seg_sc.log_to_mlflow(experiment="tgb_v3_fase_3_2", run_name="scorecard_woe" + ("_ensaio" if ENSAIO else ""), verbose=False)
run = mlflow.search_runs(experiment_names=["tgb_v3_fase_3_2"], order_by=["start_time DESC"], max_results=1).iloc[0]
artefatos_mlflow = [a.path for a in mlflow.MlflowClient().list_artifacts(run["run_id"])]
erro_log_mlflow = run.get("tags.model_log_error")

# 4.7 Saídas: holdout pontuado (vai para a 3.3) e tudo o que a documentação usa
holdout_pontuado = df_holdout[["case_id", "safra", "periodo", "target"]].copy()
for nome, pred in pred_holdout.items():
    chave = {"V3 · scorecard WoE": "scorecard", "V3 · LightGBM monotônico": "lightgbm", "V3 · XGBoost monotônico": "xgboost"}[nome]
    holdout_pontuado[f"pd_v3_{chave}"] = pred["pd"].to_numpy()
    holdout_pontuado[f"score_v3_{chave}"] = pred["score"].to_numpy()
    holdout_pontuado[f"rating_v3_{chave}"] = pred["rating"].astype(str).to_numpy()
holdout_pontuado["motivo_1_scorecard"] = pred_holdout["V3 · scorecard WoE"]["motivo_1"].to_numpy()
pl.from_pandas(holdout_pontuado).write_parquet(DIR_SAIDA / "holdout_pontuado.parquet")

resultados = {
    "ensaio": ENSAIO, "versoes": VERSOES, "amostras": df_base["amostra"].value_counts().to_dict(), "n_variaveis": len(VARIAVEIS),
    "tempos": tempos, "minutos_total": round((time.time() - inicio) / 60, 1),
    "selecao_scorecard": {"funil_base": registros(selecao_base_sc.funil), "tabela_base": registros(selecao_base_sc.tabela),
                          "funil": registros(selecao_sc.funil), "tabela": registros(selecao_sc.tabela),
                          "selecionadas": list(selecao_sc.selecionadas), "revisar": list(selecao_sc.revisar)},
    "selecao_boosting": {a: {"funil": registros(s.funil), "n_selecionadas": len(s.selecionadas) + len(s.revisar)} for a, s in selecoes_boost.items()},
    "metricas_treino": {n: registros(s.metrics()) for n, s in modelos.items()},
    "hosmer_lemeshow_validacao": {n: {k: float(v) for k, v in s.hosmer_lemeshow().items() if k != "table"} for n, s in modelos.items()},
    "ratings": {n: registros(s.rating_table()) for n, s in modelos.items()},
    "ratings_vizinhos": {n: registros(s.adjacent_rating_tests()) for n, s in modelos.items()},
    "backtest": {n: registros(s.backtest(time_col="safra")) for n, s in modelos.items()},
    "psi_rating_safra": {n: registros(s.rating_psi_by_safra(time_col="safra")) for n, s in modelos.items()},
    "variaveis_sem_cobertura_safra": SEM_COBERTURA, "categoricas_em_woe_nos_boostings": CATEGORICAS,
    "alinhamento_dobras": alinhamento_dobras,
    "scorecard_coeficientes": registros(seg_sc.model_coefficients()),
    "scorecard_vif": registros(seg_sc.vif_table()),
    "scorecard_faixas": {v: registros(seg_sc.variable_table(v, sample="DES")) for v in vars_sc},
    "arvore": {"metricas": registros(arvore.metrics()), "psi_safra": registros(arvore.psi_by_safra(time_col="safra"))},
    "holdout": resultados_holdout, "holdout_periodo": por_periodo, "calibracao_holdout": calib_holdout,
    "confiabilidade_holdout": {n: registros(reliability_table(y_h, p["pd"].to_numpy())) for n, p in pred_holdout.items()},
    "comparacao_v2": comparacao_v2, "degradacao_validacao_holdout": degradacao,
    "motivos_holdout": pred_holdout["V3 · scorecard WoE"]["motivo_1"].value_counts().head(15).to_dict(),
    "sql": {"diferenca_max_score": dif_sql, "rating_igual": rating_igual_sql, "erro": erro_sql, "linhas_testadas": len(amostra_sql)},
    "scorecard_removidas_sinal_p": removidas_sinal_p,
    "mlflow": {"run_id": run["run_id"], "artefatos": artefatos_mlflow, "erro_log": erro_log_mlflow},
}
DIR_DOC.mkdir(parents=True, exist_ok=True)
(DIR_DOC / ("resultados_ensaio.json" if ENSAIO else "resultados.json")).write_text(
    json.dumps(resultados, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
pd.DataFrame(resultados_holdout)[["modelo", "auc", "gini", "ks"]]'''),

    ("## 5. Validações", r'''met = {r["modelo"]: r for r in resultados_holdout}
sc = met["V3 · scorecard WoE"]
gini_val_sc = float(seg_sc.metrics().set_index("amostra").loc["OOT", "gini"])
assert df_base["case_id"].is_unique, "grão quebrado: case_id repetido"
assert df_base["amostra"].notna().all(), "partição sem mapeamento para a amostra da skill"
assert set(df_treino["amostra"].unique()) == {"DES", "OOT"} and (df_holdout["amostra"] == "HOLDOUT").all(), "holdout vazou para o treino"
assert (df_treino["amostra"].iloc[0] == "DES"), "DES precisa vir antes do OOT (o OOT interno é a primeira amostra ≠ DES)"
assert all(r["auc"] > 0.5 for r in resultados_holdout), "AUC < 0,5: direção do score trocada"
assert sc["ks"] > KS_MIN, "KS do scorecard no holdout abaixo do mínimo"
assert gini_val_sc - sc["gini"] < 0.05, "Gini da validação otimista frente ao holdout"
assert len(vars_sc) >= 5, "scorecard com poucas variáveis: conferir a seleção"
coefs_finais = seg_sc.model_coefficients(use_labels=False)
assert (coefs_finais["coef"] < 0).all(), "scorecard com coeficiente de WoE positivo (sinal invertido)"
assert erro_sql is None and dif_sql < 1e-6 and rating_igual_sql == 1.0, f"SQL exportado diverge do predict: {erro_sql or (dif_sql, rating_igual_sql)}"
assert "modelo" in artefatos_mlflow and erro_log_mlflow is None, f"MLflow sem o artefato do modelo: {erro_log_mlflow}"
assert all(a["dobras"] == [a["total"]] * len(a["dobras"]) for a in alinhamento_dobras.values()), f"dobra temporal com desenho diferente do vetor de monotonicidade: {alinhamento_dobras}"
assert holdout_pontuado["case_id"].is_unique and len(holdout_pontuado) == len(df_holdout), "holdout pontuado mudou o grão"
# Hosmer-Lemeshow no holdout: registrado, não exigido (com 455 mil casos e mudança de nível entre OOT_A e OOT_B, falha por construção)
print({n: round(c["hl_p_valor"], 4) for n, c in calib_holdout.items()})'''),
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
