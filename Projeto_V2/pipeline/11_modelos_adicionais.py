# Databricks notebook source
# MAGIC %md
# MAGIC # 11 — Modelos adicionais: CatBoost, LightGBM monotônico e EBM
# MAGIC
# MAGIC Três candidatos estimados nas **mesmas condições** do XGBoost do `09_modelos`: as mesmas 150 variáveis (maior IV
# MAGIC aprovadas até a etapa 5), ajuste em DES, *early stopping*/Optuna na OOS e o OOT de 2020 intocado (holdout).
# MAGIC
# MAGIC | Modelo | Por quê | Variáveis categóricas |
# MAGIC |---|---|---|
# MAGIC | **CatBoost** | trata categóricas com *ordered target statistics* (sem vazamento do target); robusto nos defaults | cruas (texto) |
# MAGIC | **LightGBM monotônico** | padrão da competição; restrição monotônica (skill `data-science`) | WoE (como no XGBoost) |
# MAGIC | **EBM** (Explainable Boosting Machine) | GAM com boosting: uma curva de efeito por variável, interpretável como um scorecard | cruas (texto) |
# MAGIC
# MAGIC Registro no MLflow/Unity Catalog com alias `@candidato`; as PDs entram em `tcc_gold.dados_com_score` e a task
# MAGIC `avaliacao` (10) passa a avaliar todos os modelos com as mesmas métricas.

# COMMAND ----------

# MAGIC %pip install catboost==1.2.7 lightgbm==4.5.0 "interpret>=0.6" optuna==4.1.0 polars==1.9.0 --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
from datetime import datetime, timezone

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from interpret.glassbox import ExplainableBoostingClassifier
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F
from sklearn.metrics import roc_auc_score

import tcc_config as cfg

dbutils.widgets.text("catalogo", cfg.CATALOGO)
dbutils.widgets.text("prefixo_schema", cfg.PREFIXO_SCHEMA)
catalogo = dbutils.widgets.get("catalogo")
prefixo = dbutils.widgets.get("prefixo_schema")
T = lambda camada, nome: cfg.tabela(camada, nome, catalogo, prefixo)  # noqa: E731

TOP_XGB, N_TRIALS, SEMENTE = 150, 10, 20261016
base = spark.table(T("gold", "base_features"))
woe = spark.table(T("gold", "base_woe"))
funil = {r["feature"]: r.asDict() for r in spark.table(T("ml", "funil_selecao")).collect()}
regras = {r["feature"]: r.asDict() for r in spark.table(T("ml", "binning_regras")).collect()}

# Mesmas 150 variáveis do XGBoost do 09: aprovadas até a etapa 5, por IV decrescente.
APROVADAS_5 = {None, "6_correlacao", "6_top60", "7_logistica", "no_scorecard"}
variaveis = sorted((f for f, r in funil.items() if r["etapa_saida"] in APROVADAS_5), key=lambda f: -funil[f]["iv"])[:TOP_XGB]
categ = [f for f in variaveis if funil[f]["tipo"] == "categorica"]
numer = [f for f in variaveis if f not in categ]
print(f"{len(variaveis)} variáveis: {len(numer)} numéricas, {len(categ)} categóricas")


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

usuario = spark.sql("SELECT current_user()").first()[0]
mlflow.set_registry_uri("databricks-uc")
experimento = mlflow.set_experiment(f"/Users/{usuario}/tcc_v2/fase3_modelos")
cliente = MlflowClient(registry_uri="databricks-uc")


def ultima_versao(nome_uc):
    return str(max(int(v.version) for v in cliente.search_model_versions(f"name='{nome_uc}'")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## LightGBM monotônico (categóricas em WoE, como o XGBoost)

# COMMAND ----------

cols_lgb = numer + [f"woe__{f}" for f in categ]
mono_lgb = [direcao(f) for f in numer] + [-1] * len(categ)      # WoE alto = risco baixo
# feature_pre_filter=False: o Optuna muda min_child_samples entre tentativas; com o pré-filtro ligado o LightGBM
# acusa "[Fatal] Reducing min_data_in_leaf..." e reconstrói o Dataset a cada vez que o valor diminui.
d_tr = lgb.Dataset(des[cols_lgb], y_des, free_raw_data=False, params={"feature_pre_filter": False})
d_va = lgb.Dataset(oos[cols_lgb], y_oos, reference=d_tr, free_raw_data=False, params={"feature_pre_filter": False})


def treinar_lgb(p):
    params = {"objective": "binary", "metric": "auc", "verbosity": -1, "seed": SEMENTE, "deterministic": True,
              "monotone_constraints": mono_lgb, "monotone_constraints_method": "advanced", **p}
    return lgb.train(params, d_tr, num_boost_round=2000, valid_sets=[d_va],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def obj_lgb(trial):
    p = {"num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
         "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
         "min_child_samples": trial.suggest_int("min_child_samples", 50, 2000, log=True),
         "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
         "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0), "bagging_freq": 1,
         "lambda_l2": trial.suggest_float("lambda_l2", 0.1, 10, log=True)}
    return treinar_lgb(p).best_score["valid_0"]["auc"]


estudo_lgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMENTE))
estudo_lgb.optimize(obj_lgb, n_trials=N_TRIALS)
modelo_lgb = treinar_lgb({**estudo_lgb.best_params, "bagging_freq": 1})
print("LightGBM mono: AUC OOS", modelo_lgb.best_score["valid_0"]["auc"], estudo_lgb.best_params)

# COMMAND ----------

# MAGIC %md
# MAGIC ## CatBoost (categóricas cruas, numéricas com a mesma monotonicidade)

# COMMAND ----------

cols_cb = numer + categ
p_tr = Pool(des[cols_cb], y_des, cat_features=categ)
p_va = Pool(oos[cols_cb], y_oos, cat_features=categ)
mono_cb = {f: direcao(f) for f in numer if direcao(f) != 0}


def treinar_cb(p):
    m = CatBoostClassifier(iterations=3000, eval_metric="AUC", random_seed=SEMENTE, od_type="Iter", od_wait=60,
                           thread_count=-1, verbose=False, monotone_constraints=mono_cb, **p)
    return m.fit(p_tr, eval_set=p_va, use_best_model=True)


def obj_cb(trial):
    p = {"depth": trial.suggest_int("depth", 4, 8),
         "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
         "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 20, log=True)}
    return treinar_cb(p).get_best_score()["validation"]["AUC"]


estudo_cb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMENTE))
estudo_cb.optimize(obj_cb, n_trials=max(4, N_TRIALS // 2))          # CatBoost é mais lento no CPU do serverless
modelo_cb = treinar_cb(estudo_cb.best_params)
print("CatBoost: AUC OOS", modelo_cb.get_best_score()["validation"]["AUC"], estudo_cb.best_params)

# COMMAND ----------

# MAGIC %md
# MAGIC ## EBM (Explainable Boosting Machine)
# MAGIC
# MAGIC Ajustado numa amostra por hash de 300 mil casos de DES (o EBM é bem mais lento que os boosters de árvore); a
# MAGIC validação interna do EBM usa parte do próprio treino, e a OOS fica para comparação.

# COMMAND ----------

idx = np.random.default_rng(SEMENTE).permutation(len(des))[:300_000]
ebm = ExplainableBoostingClassifier(feature_names=cols_cb, feature_types=["continuous"] * len(numer) + ["nominal"] * len(categ),
                                    interactions=10, outer_bags=4, max_bins=256, random_state=SEMENTE, n_jobs=-1)
ebm.fit(des.iloc[idx][cols_cb], y_des[idx])
print("EBM: AUC OOS", roc_auc_score(y_oos, ebm.predict_proba(oos[cols_cb])[:, 1]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Escores de todos os casos, registro e `dados_com_score`

# COMMAND ----------

partes = []
for m in [r["MONTH"] for r in base.select("MONTH").distinct().collect()]:
    lote = para_pandas(dados.where(F.col("MONTH") == m))
    partes.append(pd.DataFrame({
        "case_id": lote["case_id"].astype("int64"),
        "pd_lightgbm_mono": modelo_lgb.predict(lote[cols_lgb], num_iteration=modelo_lgb.best_iteration),
        "pd_catboost": modelo_cb.predict_proba(Pool(lote[cols_cb], cat_features=categ))[:, 1],
        "pd_ebm": ebm.predict_proba(lote[cols_cb])[:, 1],
    }))
novos = pd.concat(partes, ignore_index=True)
assert len(novos) == cfg.CASOS_TRAIN_BASE and novos["case_id"].is_unique
spark.createDataFrame(novos).createOrReplaceTempView("pd_adicionais")

alvo = T("gold", "dados_com_score")
fora = [c for c in ("pd_lightgbm_mono", "pd_catboost", "pd_ebm", "gerado_em") if c in spark.table(alvo).columns]
spark.sql(f"""CREATE OR REPLACE TABLE {alvo} CLUSTER BY (case_id) AS
              SELECT s.* EXCEPT ({", ".join(fora)}), n.pd_lightgbm_mono, n.pd_catboost, n.pd_ebm, current_timestamp() AS gerado_em
              FROM {alvo} s JOIN pd_adicionais n USING (case_id)""")
assert spark.table(alvo).count() == cfg.CASOS_TRAIN_BASE

pontos = pl.from_arrow(spark.table(alvo).select("particao", "target", "pd_lightgbm_mono", "pd_catboost", "pd_ebm").toArrow())
auc = {p: {c[3:]: roc_auc_score(pontos.filter(pl.col("particao") == p)["target"].to_numpy(),
                                 pontos.filter(pl.col("particao") == p)[c].to_numpy())
           for c in ("pd_lightgbm_mono", "pd_catboost", "pd_ebm")} for p in ("DES", "OOS", "OOT")}
print(json.dumps(auc, indent=1))

amostra_entrada = des[cols_cb].head(5)
registros = []
for rotulo, nome_uc, logar, params in (
    ("lightgbm_mono", "pd_lightgbm_mono", lambda: mlflow.lightgbm.log_model(modelo_lgb, artifact_path="model", input_example=des[cols_lgb].head(5),
                                                                           registered_model_name=T("ml", "pd_lightgbm_mono")), estudo_lgb.best_params),
    ("catboost", "pd_catboost", lambda: mlflow.catboost.log_model(modelo_cb, artifact_path="model", input_example=amostra_entrada,
                                                                registered_model_name=T("ml", "pd_catboost")), estudo_cb.best_params),
    ("ebm", "pd_ebm", lambda: mlflow.sklearn.log_model(ebm, artifact_path="model", input_example=amostra_entrada,
                                                      registered_model_name=T("ml", "pd_ebm")), {"interactions": 10, "outer_bags": 4}),
):
    with mlflow.start_run(run_name=rotulo) as run_:
        mlflow.log_params({**params, "n_variaveis": len(cols_cb)})
        mlflow.log_metrics({f"auc_{p.lower()}": auc[p][rotulo] for p in ("DES", "OOS", "OOT")})
        logar()
    versao = ultima_versao(T("ml", nome_uc))
    cliente.set_registered_model_alias(T("ml", nome_uc), "candidato", versao)
    registros.append({"modelo": rotulo, "nome_uc": T("ml", nome_uc), "versao": versao, "alias": "candidato",
                      "run_id": run_.info.run_id, "experimento": experimento.name, "n_variaveis": len(cols_cb),
                      "auc_des": auc["DES"][rotulo], "auc_oos": auc["OOS"][rotulo], "auc_oot": auc["OOT"][rotulo]})

# Acrescenta em tcc_ml.modelos_registrados (substitui as linhas destes três modelos).
reg = spark.table(T("ml", "modelos_registrados"))
novos_reg = spark.createDataFrame(pd.DataFrame(registros)).withColumn("gerado_em", F.current_timestamp()).select(*reg.columns)
(reg.where(~F.col("modelo").isin([r["modelo"] for r in registros])).unionByName(novos_reg)
 .write.format("delta").mode("overwrite").saveAsTable(T("ml", "modelos_registrados") + "_tmp"))
spark.sql(f"CREATE OR REPLACE TABLE {T('ml', 'modelos_registrados')} AS SELECT * FROM {T('ml', 'modelos_registrados')}_tmp")
spark.sql(f"DROP TABLE {T('ml', 'modelos_registrados')}_tmp")

# Importância: |SHAP| do LightGBM e do CatBoost, termos do EBM.
imp = []
amostra_imp = des.iloc[:20_000]
imp_lgb = np.abs(modelo_lgb.predict(amostra_imp[cols_lgb], pred_contrib=True)[:, :-1]).mean(axis=0)
imp_cb = np.abs(modelo_cb.get_feature_importance(Pool(amostra_imp[cols_cb], cat_features=categ), type="ShapValues")[:, :-1]).mean(axis=0)
termos = ebm.term_importances()
for f, a, b in zip(variaveis, list(imp_lgb), list(imp_cb)):
    imp.append({"feature": f, "conjunto": funil[f]["conjunto"], "iv": funil[f]["iv"], "shap_lightgbm": float(a), "shap_catboost": float(b),
                "ebm_importancia": float(termos[ebm.term_names_.index(f)]) if f in ebm.term_names_ else None})
(spark.createDataFrame(pd.DataFrame(imp)).withColumn("gerado_em", F.current_timestamp())
 .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(T("relatorios", "importancia_modelos_adicionais")))

dbutils.notebook.exit(json.dumps({"auc": auc, "versoes": {r["modelo"]: r["versao"] for r in registros}}))
