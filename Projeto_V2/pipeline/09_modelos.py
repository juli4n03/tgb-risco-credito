# Databricks notebook source
# MAGIC %md
# MAGIC # 09 — Modelos: scorecard (regressão logística sobre WoE) e XGBoost desafiante
# MAGIC
# MAGIC Continua o funil de `08_binning_selecao` e ajusta os dois modelos **só em DES**.
# MAGIC
# MAGIC | Etapa | Regra |
# MAGIC |---|---|
# MAGIC | 6. Redundância | correlação de WoE (amostra de DES) > 0,70 com uma variável de IV maior → sai; segue o top 60 por IV |
# MAGIC | 7. Logística | eliminação para trás: sinal errado (WoE alto = risco baixo, então β < 0) → p-valor > 0,05 → VIF > 5 → mais de 25 variáveis (sai o menor \|z\|) |
# MAGIC
# MAGIC **XGBoost**: as 150 variáveis de maior IV aprovadas até a etapa 5, valores originais (categóricas em WoE),
# MAGIC nulos nativos, hiperparâmetros por Optuna com *early stopping* na OOS. A OOS fica, portanto, contaminada
# MAGIC para o XGBoost; a comparação justa entre os modelos é no OOT.
# MAGIC
# MAGIC **XGBoost monotônico** (skill `data-science`: "boosting só com `monotone=`"): mesmas variáveis e tuning, com a
# MAGIC direção de cada variável tirada da taxa de maus por bin em DES.
# MAGIC
# MAGIC Os três modelos vão para o MLflow e para o Unity Catalog: `tcc_ml.pd_scorecard@champion` (objetivo do TCC:
# MAGIC modelo interpretável), `tcc_ml.pd_xgboost_mono@challenger` e `tcc_ml.pd_xgboost@sem_restricao` (referência).
# MAGIC Os escores de todos os casos vão para `tcc_gold.dados_com_score`.

# COMMAND ----------

# MAGIC %pip install "statsmodels>=0.14.5" xgboost==2.1.3 optuna==4.1.0 polars==1.9.0 --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
from datetime import datetime, timezone

import mlflow
import numpy as np
import optuna
import pandas as pd
import polars as pl
import statsmodels.api as sm
import xgboost as xgb
from databricks.sdk import WorkspaceClient
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F
from sklearn.metrics import roc_auc_score

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
T = lambda camada, nome: cfg.tabela(camada, nome, catalogo, prefixo)  # noqa: E731

CORR_MAX, TOP_LR, P_MAX, VIF_MAX, MAX_VARS, TOP_XGB, N_TRIALS = 0.70, 60, 0.05, 5.0, 25, 150, 10
SEMENTE = 20261016
SPINE = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "periodo", "particao"]

base = spark.table(T("gold", "base_features"))
woe = spark.table(T("gold", "base_woe"))
funil = {r["feature"]: r.asDict() for r in spark.table(T("ml", "funil_selecao")).collect()}
regras = {r["feature"]: r.asDict() for r in spark.table(T("ml", "binning_regras")).collect()}
aprovadas = sorted((f for f, r in funil.items() if r["etapa_saida"] is None), key=lambda f: -funil[f]["iv"])
print(f"{len(aprovadas)} variáveis aprovadas até a etapa 5")


def para_numpy(df_spark, colunas, dtype=np.float64, extras=()):
    """
    Spark -> Arrow -> Polars -> numpy (sem passar pelo pandas).

    Features e colunas extras (target, case_id) vêm na MESMA leitura: duas leituras separadas do
    Spark não garantem a mesma ordem de linhas.
    """
    if "case_id" in df_spark.columns:          # ordem fixa: subamostragem do XGBoost depende da ordem das linhas
        df_spark = df_spark.orderBy("case_id")
    tabela = pl.from_arrow(df_spark.select(*[F.col(f"`{c}`") for c in list(colunas) + list(extras)]).toArrow())
    X = tabela.select([pl.col(c).cast(pl.Float64) for c in colunas]).to_numpy().astype(dtype)
    return (X, *[tabela[e].to_numpy() for e in extras]) if extras else X


def ultima_versao(nome_uc):
    return str(max(int(v.version) for v in MlflowClient(registry_uri="databricks-uc").search_model_versions(f"name='{nome_uc}'")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Etapa 6: redundância entre WoE (amostra de 200 mil casos de DES)

# COMMAND ----------

des_woe = woe.where(F.col("particao") == "DES")
n_des = des_woe.count()
cols_woe = [f"woe__{f}" for f in aprovadas]
# Amostra por hash do case_id: DataFrame.sample(seed) depende do particionamento, que muda entre
# execuções no serverless, e correlações perto do corte de 0,70 decidiam diferente (achado da Fase 4).
milesimos = int(min(1.0, 200_000 / n_des) * 1000)
amostra_corr = des_woe.where(F.pmod(F.xxhash64("case_id", F.lit(SEMENTE)), F.lit(1000)) < milesimos)
X_amostra = para_numpy(amostra_corr, cols_woe)
corr = np.corrcoef(X_amostra, rowvar=False)

mantidas, saidas = [], {}
for i, f in enumerate(aprovadas):          # já em ordem decrescente de IV
    conflito = [(abs(corr[i, j]), aprovadas[j]) for j in [aprovadas.index(m) for m in mantidas] if abs(corr[i, j]) > CORR_MAX]
    if conflito:
        r, outra = max(conflito)
        saidas[f] = ("6_correlacao", f"|r| = {r:.2f} com {outra} (IV maior)")
    else:
        mantidas.append(f)
for f in mantidas[TOP_LR:]:
    saidas[f] = ("6_top60", f"fora do top {TOP_LR} por IV após a correlação")
candidatas = mantidas[:TOP_LR]
print(f"etapa 6: {len(candidatas)} candidatas à logística ({len(saidas)} saíram)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Etapa 7: regressão logística com eliminação para trás (DES completo)

# COMMAND ----------

X_des, y_des = para_numpy(des_woe, [f"woe__{f}" for f in candidatas], extras=["target"])
y_des = y_des.astype(int)


def vif(X):
    c = np.corrcoef(X, rowvar=False)
    return np.diag(np.linalg.pinv(c))


vars_lr = list(candidatas)
historico = []
while True:
    idx = [candidatas.index(v) for v in vars_lr]
    ajuste = sm.Logit(y_des, sm.add_constant(X_des[:, idx])).fit(disp=0, method="newton", maxiter=100)
    beta, pval, z = ajuste.params[1:], ajuste.pvalues[1:], ajuste.tvalues[1:]
    v = vif(X_des[:, idx]) if len(idx) > 1 else np.array([1.0])
    if (beta > 0).any():
        k, motivo = int(np.argmax(z)), "sinal invertido (β > 0 com WoE)"
    elif pval.max() > P_MAX:
        k, motivo = int(np.argmax(pval)), f"p-valor {pval.max():.3f} > {P_MAX}"
    elif v.max() > VIF_MAX:
        k, motivo = int(np.argmax(v)), f"VIF {v.max():.1f} > {VIF_MAX}"
    elif len(vars_lr) > MAX_VARS:
        k, motivo = int(np.argmin(np.abs(z))), f"parcimônia: menor |z| ({abs(z[np.argmin(np.abs(z))]):.1f}) com mais de {MAX_VARS} variáveis"
    else:
        break
    saidas[vars_lr[k]] = ("7_logistica", motivo)
    historico.append((len(vars_lr), vars_lr[k], motivo))
    vars_lr.pop(k)
print(f"etapa 7: {len(vars_lr)} variáveis no scorecard")

idx = [candidatas.index(v) for v in vars_lr]
X_final = X_des[:, idx]
v_final = vif(X_final) if len(idx) > 1 else np.array([1.0])
intercepto = float(ajuste.params[0])
coefs = pd.DataFrame({
    "feature": vars_lr, "conjunto": [funil[f]["conjunto"] for f in vars_lr],
    "coef": ajuste.params[1:], "erro_padrao": ajuste.bse[1:], "z": ajuste.tvalues[1:], "p_valor": ajuste.pvalues[1:],
    "vif": v_final, "iv": [funil[f]["iv"] for f in vars_lr], "n_bins": [regras[f]["n_bins"] for f in vars_lr],
})
auc_des_lr = roc_auc_score(y_des, ajuste.predict(sm.add_constant(X_final)))
print(f"AUC DES (scorecard): {auc_des_lr:.4f} | pseudo-R² {ajuste.prsquared:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Escore do scorecard para todos os casos (Spark)

# COMMAND ----------

logit = F.lit(intercepto)
for f, b in zip(vars_lr, coefs["coef"]):
    logit = logit + F.lit(float(b)) * F.col(f"woe__{f}")
score_lr = woe.select("case_id", (1 / (1 + F.exp(-logit))).alias("pd_scorecard"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## XGBoost desafiante

# COMMAND ----------

passaram_5 = sorted((f for f, r in funil.items() if r["etapa_saida"] is None), key=lambda f: -funil[f]["iv"])[:TOP_XGB]
categ = {f for f in passaram_5 if funil[f]["tipo"] == "categorica"}
cols_xgb = [f"woe__{f}" if f in categ else f for f in passaram_5]
dados_xgb = base.select("case_id", "particao", "MONTH", "target", *[c for c in passaram_5 if c not in categ]).join(
    woe.select("case_id", *[f"woe__{f}" for f in categ]), "case_id")

X_tr, y_tr = para_numpy(dados_xgb.where(F.col("particao") == "DES"), cols_xgb, np.float32, extras=["target"])
X_va, y_va = para_numpy(dados_xgb.where(F.col("particao") == "OOS"), cols_xgb, np.float32, extras=["target"])
d_tr = xgb.DMatrix(X_tr, label=y_tr, feature_names=cols_xgb)
d_va = xgb.DMatrix(X_va, label=y_va, feature_names=cols_xgb)

usuario = spark.sql("SELECT current_user()").first()[0]
WorkspaceClient().workspace.mkdirs(f"/Users/{usuario}/tcc_v2")
mlflow.set_registry_uri("databricks-uc")
experimento = mlflow.set_experiment(f"/Users/{usuario}/tcc_v2/fase3_modelos")


def direcao(f):
    """
    Restrição monotônica da skill data-science ("boosting só com monotone="): a direção vem da taxa de
    maus por bin no binning de DES. +1 = PD cresce com a variável; -1 = decresce; 0 = sem tendência.
    Colunas em WoE: WoE alto = risco baixo -> -1.
    """
    if f in categ:
        return -1
    r = regras[f]
    taxas = [m / (b + m) for b, m in json.loads(r["contagens"])[:r["n_bins"]] if b + m > 0]
    if len(taxas) < 2:
        return 0
    d = np.diff(taxas)
    return 1 if np.all(d >= 0) else (-1 if np.all(d <= 0) else 0)


MONOTONIA = [direcao(f) for f in passaram_5]
print(f"monotonia: {MONOTONIA.count(1)} crescentes, {MONOTONIA.count(-1)} decrescentes, {MONOTONIA.count(0)} livres")


def treinar(params, monotone=None):
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "seed": SEMENTE, **params}
    if monotone:
        p["monotone_constraints"] = "(" + ",".join(str(v) for v in monotone) + ")"
    return xgb.train(p, d_tr, num_boost_round=1500, evals=[(d_va, "oos")], early_stopping_rounds=50, verbose_eval=False)


def otimizar(rotulo, monotone=None):
    def objetivo(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "eta": trial.suggest_float("eta", 0.03, 0.2, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 100, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "lambda": trial.suggest_float("lambda", 0.1, 10, log=True),
        }
        with mlflow.start_run(nested=True, run_name=f"{rotulo}_trial_{trial.number}"):
            m = treinar(params, monotone)
            mlflow.log_params(params)
            mlflow.log_metrics({"auc_oos": m.best_score, "best_iteration": m.best_iteration})
        return m.best_score

    with mlflow.start_run(run_name=f"{rotulo}_optuna"):
        estudo_ = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMENTE))
        estudo_.optimize(objetivo, n_trials=N_TRIALS)
    modelo_ = treinar(estudo_.best_params, monotone)
    print(f"{rotulo}: AUC OOS {modelo_.best_score:.4f} em {modelo_.best_iteration} árvores; {estudo_.best_params}")
    return estudo_, modelo_


estudo, melhor = otimizar("xgboost")
estudo_mono, melhor_mono = otimizar("xgboost_mono", MONOTONIA)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Escore dos XGBoost para todos os casos (em lotes por safra) e importâncias

# COMMAND ----------

partes = []
for m in [r["MONTH"] for r in base.select("MONTH").distinct().collect()]:
    X, ids = para_numpy(dados_xgb.where(F.col("MONTH") == m), cols_xgb, np.float32, extras=["case_id"])
    dm = xgb.DMatrix(X, feature_names=cols_xgb)
    partes.append(pd.DataFrame({
        "case_id": ids.astype("int64"),
        "pd_xgboost": melhor.predict(dm, iteration_range=(0, melhor.best_iteration + 1)).astype("float64"),
        "pd_xgboost_mono": melhor_mono.predict(dm, iteration_range=(0, melhor_mono.best_iteration + 1)).astype("float64"),
    }))
score_xgb = spark.createDataFrame(pd.concat(partes, ignore_index=True))

amostra = X_tr[np.random.default_rng(SEMENTE).choice(len(X_tr), size=min(20_000, len(X_tr)), replace=False)]


def importancias(modelo_, rotulo):
    shap = modelo_.predict(xgb.DMatrix(amostra, feature_names=cols_xgb), pred_contribs=True,
                           iteration_range=(0, modelo_.best_iteration + 1))[:, :-1]
    ganho = modelo_.get_score(importance_type="total_gain")
    return pd.DataFrame({
        "modelo": rotulo, "feature": passaram_5, "coluna_modelo": cols_xgb,
        "conjunto": [funil[f]["conjunto"] for f in passaram_5], "iv": [funil[f]["iv"] for f in passaram_5],
        "monotonia": MONOTONIA, "shap_medio_abs": np.abs(shap).mean(axis=0),
        "ganho_total": [float(ganho.get(c, 0.0)) for c in cols_xgb],
    }).sort_values("shap_medio_abs", ascending=False)


importancia = pd.concat([importancias(melhor_mono, "xgboost_mono"), importancias(melhor, "xgboost")], ignore_index=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## `tcc_gold.dados_com_score`

# COMMAND ----------

agora = datetime.now(timezone.utc)
dados = (base.select(*SPINE).join(score_lr, "case_id").join(score_xgb, "case_id")
         .withColumn("gerado_em", F.lit(agora)))
(dados.write.format("delta").mode("overwrite").option("overwriteSchema", "true").clusterBy("case_id")
 .saveAsTable(T("gold", "dados_com_score")))
spark.sql(f"COMMENT ON TABLE {T('gold', 'dados_com_score')} IS 'TCC V2 - PD do scorecard (champion), do XGBoost monotônico (challenger) e do XGBoost sem restrição'")
assert spark.table(T("gold", "dados_com_score")).count() == cfg.CASOS_TRAIN_BASE
COLUNA_PD = {"scorecard": "pd_scorecard", "xgboost_mono": "pd_xgboost_mono", "xgboost": "pd_xgboost"}
pontos = pl.from_arrow(spark.table(T("gold", "dados_com_score"))
                       .select("particao", "target", *COLUNA_PD.values()).toArrow())
auc = {}
for p in ("DES", "OOS", "OOT"):
    v = pontos.filter(pl.col("particao") == p)
    auc[p] = {m: roc_auc_score(v["target"].to_numpy(), v[c].to_numpy()) for m, c in COLUNA_PD.items()}
print(json.dumps(auc, indent=1))

# COMMAND ----------

# MAGIC %md
# MAGIC ## MLflow + Unity Catalog

# COMMAND ----------

class Scorecard(mlflow.pyfunc.PythonModel):
    """Aplica os bins e o WoE ajustados em DES aos valores originais e devolve a PD da logística."""

    def __init__(self, regras, variaveis, coefs, intercepto):
        self.regras = {v: regras[v] for v in variaveis}
        self.variaveis, self.coefs, self.intercepto = list(variaveis), list(coefs), intercepto

    def _woe(self, v, x):
        r = self.regras[v]
        splits, woe = json.loads(r["splits"]), np.array(json.loads(r["woe"]))
        if r["tipo"] == "numerica":
            xv = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
            saida = woe[np.searchsorted(np.array(splits, dtype=float), xv, side="right")]
            return np.where(np.isnan(xv), r["woe_nulo"], saida)
        mapa = {c: w for grupo, w in zip(splits, woe) for c in grupo}
        return np.array([r["woe_nulo"] if pd.isna(c) else mapa.get(str(c), r["woe_outros"]) for c in x], dtype=float)

    def predict(self, context, model_input, params=None):
        logit = self.intercepto + sum(b * self._woe(v, model_input[v]) for v, b in zip(self.variaveis, self.coefs))
        return pd.DataFrame({"pd": 1 / (1 + np.exp(-logit))})


cliente = MlflowClient(registry_uri="databricks-uc")
modelo_sc = Scorecard(regras, vars_lr, coefs["coef"].tolist(), intercepto)
exemplo = base.where(F.col("particao") == "DES").select("case_id", *vars_lr).limit(2000).toPandas()
conferencia = exemplo[["case_id"]].merge(spark.table(T("gold", "dados_com_score"))
                                         .where(F.col("case_id").isin(exemplo["case_id"].tolist()))
                                         .select("case_id", "pd_scorecard").toPandas(), on="case_id")
diferenca = np.abs(modelo_sc.predict(None, exemplo.set_index("case_id").loc[conferencia["case_id"]].reset_index())["pd"].to_numpy()
                   - conferencia["pd_scorecard"].to_numpy()).max()
print(f"pyfunc x Spark: maior diferença de PD = {diferenca:.2e}")
assert diferenca < 1e-9, "o modelo registrado não reproduz o escore calculado no Spark"

with mlflow.start_run(run_name="scorecard_logistica") as run_sc:
    mlflow.log_params({"n_variaveis": len(vars_lr), "corr_max": CORR_MAX, "p_max": P_MAX, "vif_max": VIF_MAX,
                       "max_vars": MAX_VARS, "intercepto": intercepto})
    mlflow.log_metrics({"auc_des": auc["DES"]["scorecard"], "auc_oos": auc["OOS"]["scorecard"],
                        "auc_oot": auc["OOT"]["scorecard"], "pseudo_r2": ajuste.prsquared})
    mlflow.log_text(coefs.to_csv(index=False), "coeficientes.csv")
    mlflow.log_dict({v: {k: x for k, x in regras[v].items() if k != "gerado_em"} for v in vars_lr}, "regras_binning.json")
    entrada = exemplo[vars_lr].head(5)
    mlflow.pyfunc.log_model(artifact_path="model", python_model=modelo_sc, input_example=entrada,
                            signature=infer_signature(entrada, modelo_sc.predict(None, entrada)),
                            pip_requirements=["numpy", "pandas"],
                            registered_model_name=T("ml", "pd_scorecard"))
versao_sc = ultima_versao(T("ml", "pd_scorecard"))
cliente.set_registered_model_alias(T("ml", "pd_scorecard"), "champion", versao_sc)

def registrar_xgb(modelo_, estudo_, rotulo, nome_uc, alias, monotone=None):
    with mlflow.start_run(run_name=rotulo) as run_:
        mlflow.log_params({**estudo_.best_params, "n_variaveis": len(cols_xgb), "best_iteration": modelo_.best_iteration,
                           "monotone": bool(monotone)})
        mlflow.log_metrics({f"auc_{p.lower()}": auc[p][rotulo] for p in ("DES", "OOS", "OOT")})
        mlflow.log_text(importancia[importancia["modelo"] == rotulo].to_csv(index=False), "importancia.csv")
        if monotone:
            mlflow.log_dict(dict(zip(cols_xgb, monotone)), "monotonia.json")
        mlflow.xgboost.log_model(modelo_, artifact_path="model", input_example=pd.DataFrame(X_tr[:5], columns=cols_xgb),
                                 registered_model_name=T("ml", nome_uc))
    versao_ = ultima_versao(T("ml", nome_uc))
    cliente.set_registered_model_alias(T("ml", nome_uc), alias, versao_)
    return run_, versao_


# A skill data-science pede boosting com monotonicidade para comitê: o monotônico é o challenger;
# o XGBoost sem restrição fica registrado como referência (alias sem_restricao).
run_mono, versao_mono = registrar_xgb(melhor_mono, estudo_mono, "xgboost_mono", "pd_xgboost_mono", "challenger", MONOTONIA)
run_xgb, versao_xgb = registrar_xgb(melhor, estudo, "xgboost", "pd_xgboost", "sem_restricao")
try:
    cliente.delete_registered_model_alias(T("ml", "pd_xgboost"), "challenger")   # alias das execuções anteriores
except Exception:  # noqa: BLE001  alias inexistente
    pass

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tabelas de saída

# COMMAND ----------

def gravar_pandas(df, nome, comentario):
    (spark.createDataFrame(df).withColumn("gerado_em", F.lit(agora))
     .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(T(nome[0], nome[1])))
    spark.sql(f"COMMENT ON TABLE {T(nome[0], nome[1])} IS '{comentario}'")


gravar_pandas(coefs.assign(intercepto=intercepto), ("ml", "coeficientes"), "TCC V2 - coeficientes do scorecard (logística sobre WoE, ajustada em DES)")
gravar_pandas(importancia, ("relatorios", "importancia_xgb"), "TCC V2 - importância das variáveis dos XGBoost (SHAP médio absoluto e ganho; monotonia imposta)")
gravar_pandas(pd.DataFrame(historico, columns=["n_variaveis_antes", "feature", "motivo"]),
              ("relatorios", "historico_logistica"), "TCC V2 - passos da eliminação para trás da logística")
gravar_pandas(pd.DataFrame([
    {"modelo": "scorecard", "nome_uc": T("ml", "pd_scorecard"), "versao": versao_sc,
     "alias": "champion", "run_id": run_sc.info.run_id, "experimento": experimento.name, "n_variaveis": len(vars_lr),
     "auc_des": auc["DES"]["scorecard"], "auc_oos": auc["OOS"]["scorecard"], "auc_oot": auc["OOT"]["scorecard"]},
    {"modelo": "xgboost_mono", "nome_uc": T("ml", "pd_xgboost_mono"), "versao": versao_mono,
     "alias": "challenger", "run_id": run_mono.info.run_id, "experimento": experimento.name, "n_variaveis": len(cols_xgb),
     "auc_des": auc["DES"]["xgboost_mono"], "auc_oos": auc["OOS"]["xgboost_mono"], "auc_oot": auc["OOT"]["xgboost_mono"]},
    {"modelo": "xgboost", "nome_uc": T("ml", "pd_xgboost"), "versao": versao_xgb,
     "alias": "sem_restricao", "run_id": run_xgb.info.run_id, "experimento": experimento.name, "n_variaveis": len(cols_xgb),
     "auc_des": auc["DES"]["xgboost"], "auc_oos": auc["OOS"]["xgboost"], "auc_oot": auc["OOT"]["xgboost"]},
]), ("ml", "modelos_registrados"), "TCC V2 - modelos registrados no Unity Catalog (MLflow)")

# Fecha o funil com as etapas 6 e 7.
atualizacoes = [(f, e, m) for f, (e, m) in saidas.items()]
if atualizacoes:
    spark.createDataFrame(atualizacoes, "feature STRING, etapa STRING, motivo STRING").createOrReplaceTempView("saidas_6_7")
    spark.sql(f"""MERGE INTO {T('ml', 'funil_selecao')} f USING saidas_6_7 s ON f.feature = s.feature
                  WHEN MATCHED THEN UPDATE SET etapa_saida = s.etapa, motivo = s.motivo""")
spark.createDataFrame([(f,) for f in vars_lr], "feature STRING").createOrReplaceTempView("no_modelo")
spark.sql(f"""MERGE INTO {T('ml', 'funil_selecao')} f USING no_modelo s ON f.feature = s.feature
              WHEN MATCHED THEN UPDATE SET etapa_saida = 'no_scorecard', motivo = 'variável do modelo final'""")

dbutils.notebook.exit(json.dumps({"variaveis_scorecard": len(vars_lr), "auc": auc,
                                  "versao_scorecard": versao_sc, "versao_xgboost_mono": versao_mono,
                                  "versao_xgboost": versao_xgb}))
