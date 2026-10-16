# Databricks notebook source
# MAGIC %md
# MAGIC # 11 — Modelo adicional (uma iteração por modelo): LightGBM monotônico, CatBoost ou EBM
# MAGIC
# MAGIC Roda dentro de um `for_each` do Job da Fase 3 (parâmetro `modelo`), nas **mesmas condições** do XGBoost do
# MAGIC `09_modelos`: as mesmas 150 variáveis (maior IV aprovadas até a etapa 5), ajuste em DES, validação na OOS e o OOT
# MAGIC de 2020 intocado (holdout). Cada iteração grava as próprias tabelas, então um modelo lento não derruba os outros;
# MAGIC a task `juntar_adicionais` (12) leva as PDs para `tcc_gold.dados_com_score`.
# MAGIC
# MAGIC | Modelo | Por quê | Categóricas | Ajuste |
# MAGIC |---|---|---|---|
# MAGIC | **LightGBM monotônico** | padrão da competição; monotonicidade (skill `data-science`) | WoE | Optuna, 10 tentativas, *early stopping* na OOS |
# MAGIC | **CatBoost** | categóricas com *ordered target statistics* (sem vazamento do target) | cruas | parâmetros fixos (ver abaixo) |
# MAGIC | **EBM** | GAM com boosting: uma curva de efeito por variável, interpretável como um scorecard | cruas | aditivo puro, amostra de 200 mil |
# MAGIC
# MAGIC **CatBoost sem Optuna:** na primeira execução, cada tentativa levou de 22 a 55 min no CPU do serverless e as duas
# MAGIC concluídas ficaram com a mesma AUC na OOS (0,8012 e 0,8010) — o Job estourou 4 h. Usamos os parâmetros da melhor delas.

# COMMAND ----------

# MAGIC %pip install catboost==1.2.7 lightgbm==4.5.0 "interpret>=0.6" optuna==4.1.0 polars==1.9.0 --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import time

import mlflow
import numpy as np
import optuna
import pandas as pd
import polars as pl
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F
from sklearn.metrics import roc_auc_score

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
dbutils.widgets.text("modelo", "lightgbm_mono")
catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
MODELO = dbutils.widgets.get("modelo")
assert MODELO in ("lightgbm_mono", "catboost", "ebm"), MODELO
T = lambda camada, nome: cfg.tabela(camada, nome, catalogo, prefixo)  # noqa: E731

TOP_XGB, N_TRIALS, SEMENTE = 150, 10, 20261016
PARAMS_CATBOOST = {"depth": 5, "learning_rate": 0.10473792708291689, "l2_leaf_reg": 2.8611797683969846}
inicio = time.time()

base = spark.table(T("gold", "base_features"))
woe = spark.table(T("gold", "base_woe"))
funil = {r["feature"]: r.asDict() for r in spark.table(T("ml", "funil_selecao")).collect()}
regras = {r["feature"]: r.asDict() for r in spark.table(T("ml", "binning_regras")).collect()}

# Mesmas 150 variáveis do XGBoost do 09: aprovadas até a etapa 5, por IV decrescente.
APROVADAS_5 = {None, "6_correlacao", "6_top60", "7_logistica", "no_scorecard"}
variaveis = sorted((f for f, r in funil.items() if r["etapa_saida"] in APROVADAS_5), key=lambda f: -funil[f]["iv"])[:TOP_XGB]
categ = [f for f in variaveis if funil[f]["tipo"] == "categorica"]
numer = [f for f in variaveis if f not in categ]
cols_raw = numer + categ                                   # CatBoost e EBM: categóricas cruas
cols_lgb = numer + [f"woe__{f}" for f in categ]            # LightGBM: categóricas em WoE (como o XGBoost)
print(f"{MODELO}: {len(variaveis)} variáveis ({len(numer)} numéricas, {len(categ)} categóricas)")


def direcao(f):
    """Mesma regra do 09: direção da taxa de maus por bin em DES (+1 / -1 / 0)."""
    r = regras[f]
    taxas = [m / (b + m) for b, m in json.loads(r["contagens"])[:r["n_bins"]] if b + m > 0]
    if len(taxas) < 2:
        return 0
    d = np.diff(taxas)
    return 1 if np.all(d >= 0) else (-1 if np.all(d <= 0) else 0)


dados = (base.select("case_id", "particao", "MONTH", "target", *numer, *categ)
         .join(woe.select("case_id", *[F.col(f"woe__{f}") for f in categ]), "case_id"))


def para_pandas(df_spark):
    """Spark -> Arrow -> Polars -> pandas, ordenado por case_id (ordem fixa = treino reprodutível)."""
    t = pl.from_arrow(df_spark.orderBy("case_id").toArrow())
    t = t.with_columns([pl.col(c).cast(pl.Float64) for c in numer + [f"woe__{f}" for f in categ]])
    t = t.with_columns([pl.col(c).fill_null("NA").cast(pl.Utf8) for c in categ])
    return t.to_pandas()


des, oos = para_pandas(dados.where(F.col("particao") == "DES")), para_pandas(dados.where(F.col("particao") == "OOS"))
y_des, y_oos = des["target"].to_numpy(), oos["target"].to_numpy()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ajuste

# COMMAND ----------

if MODELO == "lightgbm_mono":
    import lightgbm as lgb
    mono = [direcao(f) for f in numer] + [-1] * len(categ)        # WoE alto = risco baixo
    # feature_pre_filter=False: o Optuna muda min_child_samples entre tentativas.
    d_tr = lgb.Dataset(des[cols_lgb], y_des, free_raw_data=False, params={"feature_pre_filter": False})
    d_va = lgb.Dataset(oos[cols_lgb], y_oos, reference=d_tr, free_raw_data=False, params={"feature_pre_filter": False})

    def treinar(p):
        params = {"objective": "binary", "metric": "auc", "verbosity": -1, "seed": SEMENTE, "deterministic": True,
                  "monotone_constraints": mono, "monotone_constraints_method": "advanced", "bagging_freq": 1, **p}
        return lgb.train(params, d_tr, num_boost_round=2000, valid_sets=[d_va], callbacks=[lgb.early_stopping(50, verbose=False)])

    def objetivo(trial):
        p = {"num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
             "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
             "min_child_samples": trial.suggest_int("min_child_samples", 50, 2000, log=True),
             "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
             "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
             "lambda_l2": trial.suggest_float("lambda_l2", 0.1, 10, log=True)}
        return treinar(p).best_score["valid_0"]["auc"]

    estudo = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMENTE))
    estudo.optimize(objetivo, n_trials=N_TRIALS)
    params = estudo.best_params
    modelo = treinar(params)
    prever = lambda df: modelo.predict(df[cols_lgb], num_iteration=modelo.best_iteration)  # noqa: E731
    shap = np.abs(modelo.predict(des.iloc[:20_000][cols_lgb], pred_contrib=True)[:, :-1]).mean(axis=0)
    importancia = dict(zip(numer + categ, shap))          # mesma ordem de cols_lgb (numéricas, depois categóricas)
    logar = lambda nome: mlflow.lightgbm.log_model(modelo, artifact_path="model", input_example=des[cols_lgb].head(5),  # noqa: E731
                                                   registered_model_name=nome)

elif MODELO == "catboost":
    from catboost import CatBoostClassifier, Pool
    mono = {f: direcao(f) for f in numer if direcao(f) != 0}
    params = dict(PARAMS_CATBOOST)
    modelo = CatBoostClassifier(iterations=3000, eval_metric="AUC", random_seed=SEMENTE, od_type="Iter", od_wait=60,
                                thread_count=-1, verbose=False, monotone_constraints=mono, **params)
    modelo.fit(Pool(des[cols_raw], y_des, cat_features=categ), eval_set=Pool(oos[cols_raw], y_oos, cat_features=categ),
               use_best_model=True)
    prever = lambda df: modelo.predict_proba(Pool(df[cols_raw], cat_features=categ))[:, 1]  # noqa: E731
    shap = np.abs(modelo.get_feature_importance(Pool(des.iloc[:20_000][cols_raw], cat_features=categ),
                                                type="ShapValues")[:, :-1]).mean(axis=0)
    importancia = dict(zip(cols_raw, shap))
    logar = lambda nome: mlflow.catboost.log_model(modelo, artifact_path="model", input_example=des[cols_raw].head(5),  # noqa: E731
                                                   registered_model_name=nome)

else:   # ebm
    from interpret.glassbox import ExplainableBoostingClassifier
    params = {"interactions": 0, "outer_bags": 4, "max_bins": 256, "amostra_des": 200_000}
    idx = np.random.default_rng(SEMENTE).permutation(len(des))[:params["amostra_des"]]
    modelo = ExplainableBoostingClassifier(feature_names=cols_raw, feature_types=["continuous"] * len(numer) + ["nominal"] * len(categ),
                                           interactions=0, outer_bags=4, max_bins=256, random_state=SEMENTE, n_jobs=-1)
    modelo.fit(des.iloc[idx][cols_raw], y_des[idx])
    prever = lambda df: modelo.predict_proba(df[cols_raw])[:, 1]  # noqa: E731
    importancia = dict(zip(modelo.term_names_, modelo.term_importances()))
    logar = lambda nome: mlflow.sklearn.log_model(modelo, artifact_path="model", input_example=des[cols_raw].head(5),  # noqa: E731
                                                  registered_model_name=nome)

auc_oos = roc_auc_score(y_oos, prever(oos))
print(f"{MODELO}: AUC OOS {auc_oos:.4f} | {params} | {(time.time() - inicio) / 60:.1f} min")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Escore de todos os casos, registro no MLflow/UC e tabelas da iteração

# COMMAND ----------

partes = []
for m in [r["MONTH"] for r in base.select("MONTH").distinct().collect()]:
    lote = para_pandas(dados.where(F.col("MONTH") == m))
    partes.append(pd.DataFrame({"case_id": lote["case_id"].astype("int64"), "pd": prever(lote).astype("float64"),
                                "particao": lote["particao"], "target": lote["target"].astype("int64")}))
scores = pd.concat(partes, ignore_index=True)
assert len(scores) == cfg.CASOS_TRAIN_BASE and scores["case_id"].is_unique
auc = {p: float(roc_auc_score(scores.loc[scores["particao"] == p, "target"], scores.loc[scores["particao"] == p, "pd"]))
       for p in ("DES", "OOS", "OOT")}
print(json.dumps(auc, indent=1))

(spark.createDataFrame(scores[["case_id", "pd"]]).write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(T("gold", f"pd_adicional_{MODELO}")))

usuario = spark.sql("SELECT current_user()").first()[0]
mlflow.set_registry_uri("databricks-uc")
experimento = mlflow.set_experiment(f"/Users/{usuario}/tcc_v2/fase3_modelos")
cliente = MlflowClient(registry_uri="databricks-uc")
nome_uc = T("ml", f"pd_{MODELO}")
with mlflow.start_run(run_name=MODELO) as run_:
    mlflow.log_params({**{k: v for k, v in params.items()}, "n_variaveis": len(variaveis)})
    mlflow.log_metrics({f"auc_{p.lower()}": v for p, v in auc.items()})
    logar(nome_uc)
versao = str(max(int(v.version) for v in cliente.search_model_versions(f"name='{nome_uc}'")))
cliente.set_registered_model_alias(nome_uc, "candidato", versao)

registro = pd.DataFrame([{"modelo": MODELO, "nome_uc": nome_uc, "versao": versao, "alias": "candidato", "run_id": run_.info.run_id,
                          "experimento": experimento.name, "n_variaveis": len(variaveis), "auc_des": auc["DES"],
                          "auc_oos": auc["OOS"], "auc_oot": auc["OOT"], "minutos": round((time.time() - inicio) / 60, 1),
                          "parametros": json.dumps(params)}])
(spark.createDataFrame(registro).write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(T("ml", f"registro_adicional_{MODELO}")))
imp = pd.DataFrame([{"modelo": MODELO, "feature": f, "conjunto": funil[f]["conjunto"], "iv": funil[f]["iv"],
                     "importancia": float(importancia.get(f, importancia.get(f"woe__{f}", 0.0)))} for f in variaveis])
(spark.createDataFrame(imp).write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(T("relatorios", f"importancia_adicional_{MODELO}")))

dbutils.notebook.exit(json.dumps({"modelo": MODELO, "auc": auc, "versao": versao, "minutos": registro["minutos"][0]}))
