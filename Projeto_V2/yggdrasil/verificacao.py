"""
Verificação cruzada da Fase 3 com o motor da skill data-science (Yggdrasil 0.0.22) e a triagem da skill
data-profiler, na amostra exportada por `exportar_amostra.py`.

Contrato de amostras da skill: DES (ajuste) e "OOT" de validação (a nossa OOS) entram no ModelSegmenter;
o HOLDOUT (o nosso OOT de 2020) fica fora e só é pontuado no fim. Os modelos da Fase 3 (treinados no DES
completo, no Databricks) são avaliados nas mesmas linhas do holdout.

    ~/.claude-local/venvs/data-science/Scripts/python Projeto_V2/yggdrasil/verificacao.py
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import data_profiler as dp
import numpy as np
import pandas as pd
import yggdrasil
from yggdrasil.credit_risk.model import ModelSegmenter
from yggdrasil.metrics import bootstrap_metrics_ci, classification_metrics

AQUI = Path(__file__).resolve().parent
SAIDA = AQUI.parents[0] / "documentacao" / "fase_3" / "verificacao_yggdrasil.json"
KS_MIN = 0.30
inicio = time.time()

# 1. Dados --------------------------------------------------------------------------------------------
df = pd.read_parquet(AQUI / "dados" / "amostra.parquet")
var = json.loads((AQUI / "dados" / "variaveis.json").read_text(encoding="utf-8"))
FEATS, PDS = var["features"], var["pds"]
df["date_decision"] = pd.to_datetime(df["date_decision"])
df["amostra"] = df["particao"].map({"DES": "DES", "OOS": "OOT", "OOT": "HOLDOUT"})
df["safra"] = df["date_decision"].dt.strftime("%Y-%m")
assert df["case_id"].is_unique and df["amostra"].notna().all()
treino = df[df["amostra"].isin(["DES", "OOT"])].sort_values("amostra", key=lambda s: s.map({"DES": 0, "OOT": 1}), kind="stable")
holdout = df[df["amostra"] == "HOLDOUT"]
tamanhos = df["amostra"].value_counts().to_dict()
print("amostras:", tamanhos, "| features:", len(FEATS))

# 2. Triagem (skill data-profiler): poder preditivo em DES, validação na OOS, estabilidade por safra -------
des, val = treino[treino["amostra"] == "DES"], treino[treino["amostra"] == "OOT"]
pp = dp.poder_preditivo(des[FEATS + ["target", "safra"]], "target", colunas=FEATS, coluna_safra="safra",
                        df_validacao=val[FEATS + ["target", "safra"]])
resumo_pp = pp.resumo.to_pandas() if hasattr(pp.resumo, "to_pandas") else pp.resumo.copy()   # data_profiler devolve Polars
print("data_profiler:", resumo_pp.columns.tolist()[:20])

# 3. Scorecard WoE do Yggdrasil -------------------------------------------------------------------------
seg = ModelSegmenter(treino[["case_id", "date_decision", "target", "amostra"] + FEATS], target="target",
                     sample_col="amostra", ref_sample="DES", date_col="date_decision", features=FEATS,
                     random_state=42, verbose=False)
selecao = seg.select_features()
seg.fit(algorithm="logistica", transform="woe")
seg.build_ratings(method="quantil", n_ratings="auto")
met_sc = seg.metrics()
hl_sc = seg.hosmer_lemeshow()
pred_sc = seg.predict(holdout[["case_id", "date_decision", "target", "amostra"] + FEATS])
risco_sc = -pred_sc["score"].to_numpy()          # score do Yggdrasil: maior = MENOS risco
selecionadas = list(selecao.selecionadas) + list(selecao.revisar)

# 4. XGBoost monotônico do Yggdrasil (tuning na validação, como a skill descreve) ------------------------
seg_x = ModelSegmenter(treino[["case_id", "date_decision", "target", "amostra"] + FEATS], target="target",
                       sample_col="amostra", ref_sample="DES", date_col="date_decision", features=FEATS,
                       random_state=42, verbose=False)
seg_x.select_features()
seg_x.tune_optuna(algorithm="xgboost", n_trials=15, transform="raw", monotone="auto", random_state=42)
met_x = seg_x.metrics()
pred_x = seg_x.predict(holdout[["case_id", "date_decision", "target", "amostra"] + FEATS])
risco_x = -pred_x["score"].to_numpy()


# 5. Holdout: Yggdrasil x Fase 3 nas mesmas linhas -------------------------------------------------------
def avaliar(nome, risco):
    m = classification_metrics(holdout["target"].to_numpy(), risco)
    ci = bootstrap_metrics_ci(holdout["target"].to_numpy(), risco, metrics=("auc", "ks"), seed=42)
    return {"modelo": nome, "auc": m["auc"], "gini": m["gini"], "ks": m["ks"],
            "auc_ic": [ci[0]["ic_low"], ci[0]["ic_high"]], "ks_ic": [ci[1]["ic_low"], ci[1]["ic_high"]]}


nomes_fase3 = {"pd_scorecard": "Fase 3 · scorecard", "pd_xgboost_mono": "Fase 3 · XGBoost monotônico",
               "pd_xgboost": "Fase 3 · XGBoost sem restrição"}
holdout_metricas = [avaliar("Yggdrasil · scorecard WoE", risco_sc), avaliar("Yggdrasil · XGBoost monotônico", risco_x)]
holdout_metricas += [avaliar(nomes_fase3[p], holdout[p].to_numpy()) for p in PDS if p in nomes_fase3]


def tabela(met):
    return met.reset_index().to_dict(orient="records") if "amostra" not in met.columns else met.to_dict(orient="records")


gini_val_sc = float(met_sc.set_index("amostra").loc["OOT", "gini"])
checagens = {
    "auc_holdout_maior_0_5": holdout_metricas[0]["auc"] > 0.5,
    "ks_holdout_maior_ks_min": holdout_metricas[0]["ks"] > KS_MIN,
    "gap_gini_validacao_menos_holdout_menor_0_05": gini_val_sc - holdout_metricas[0]["gini"] < 0.05,
    "hosmer_lemeshow_p_maior_0_05": hl_sc["p_value"] > 0.05,
}
assert checagens["auc_holdout_maior_0_5"], "AUC < 0,5: direção do score trocada"

resultado = {
    "gerado_em": datetime.now(timezone.utc).isoformat(), "yggdrasil": yggdrasil.__version__,
    "versoes": {"pandas": pd.__version__, "numpy": np.__version__}, "minutos": round((time.time() - inicio) / 60, 1),
    "amostras": tamanhos, "n_features_candidatas": len(FEATS),
    "data_profiler": {
        "colunas": resumo_pp.columns.tolist(),
        "resumo": json.loads(resumo_pp.head(60).to_json(orient="records", force_ascii=False)),
    },
    "selecao_funil": json.loads(selecao.funil.to_json(orient="records", force_ascii=False)),
    "selecao_tabela": json.loads(selecao.tabela.to_json(orient="records", force_ascii=False)),
    "selecionadas_scorecard": selecionadas,
    "revisar": list(selecao.revisar),
    "metricas_scorecard": json.loads(met_sc.to_json(orient="records", force_ascii=False)),
    "metricas_xgb": json.loads(met_x.to_json(orient="records", force_ascii=False)),
    "hosmer_lemeshow_scorecard": {k: (float(v) if isinstance(v, (int, float, np.floating)) else None) for k, v in hl_sc.items() if k != "table"},
    "ratings": json.loads(seg.rating_table().to_json(orient="records", force_ascii=False)),
    "backtest": json.loads(seg.backtest().to_json(orient="records", force_ascii=False, date_format="iso")),
    "holdout": holdout_metricas,
    "checagens_skill": checagens,
}
SAIDA.write_text(json.dumps(resultado, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps({"holdout": holdout_metricas, "checagens": checagens, "minutos": resultado["minutos"]}, ensure_ascii=False, indent=1))
