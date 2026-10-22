"""
Ensaio da skill data-profiler (backend Polars) na amostra da V2, antes de gastar cota do Databricks na base inteira.

Amostra: `v3/dados/amostra_v2_yggdrasil.parquet`, exportada por `v2/Projeto_V2/yggdrasil/exportar_amostra.py`
(15% de DES e 30% de OOS por hash do case_id, 194 variáveis que passaram da etapa 5 do funil da V2). Não é a triagem
final: serve para validar as chamadas, escolher a configuração e achar problemas cedo. Grava
`documentacao/fase_3_0/ensaio_profiler.json`.

    ~/.claude-local/venvs/data-science/Scripts/python v3/documentacao/_gerador/ensaio_profiler_3_0.py
"""

import json
import sys
import time
import warnings
from pathlib import Path

V3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V3.parent))
from v3.lib import kit  # noqa: E402

VERSOES = kit.confere()
import polars as pl  # noqa: E402
from data_profiler import CorrelacaoConfig, PoderPreditivoConfig, ProfileConfig, correlate, poder_preditivo, profile  # noqa: E402

warnings.filterwarnings("ignore")
AMOSTRA = V3 / "dados" / "amostra_v2_yggdrasil.parquet"
SAIDA = V3 / "documentacao" / "fase_3_0" / "ensaio_profiler.json"
METADADOS = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "periodo", "particao"]


def base(particao: str) -> pl.LazyFrame:
    lf = pl.scan_parquet(AMOSTRA)
    pds = [c for c in lf.collect_schema() if c.startswith("pd_")]
    return (lf.filter(pl.col("particao") == particao).drop(pds)
            .with_columns(pl.format("{}-{}", (pl.col("MONTH") // 100).cast(pl.String),
                                    (pl.col("MONTH") % 100).cast(pl.String).str.zfill(2)).alias("safra")))


def rodada(lf_des, lf_oos, pct_nulos: float) -> dict:
    ign = [c for c in METADADOS if c != "target"]
    t = time.time()
    prof = profile(lf_des, coluna_safra="safra", target="target", ignorar=ign,
                   config=ProfileConfig(persistir=False, pct_nulos_max_eleita=pct_nulos))
    pp = poder_preditivo(lf_des, "target", coluna_safra="safra", safra_referencia="2019-01", df_validacao=lf_oos,
                         profile_result=prof, config=PoderPreditivoConfig(metodo_binning="otimo", monotonicidade="auto",
                                                                          importancia_multivariada=False, seed=20261022))
    eleicao = prof.resumo().group_by("variavel_eleita", "motivo").agg(pl.col("qtd").sum()).sort("qtd", descending=True)
    return {"pct_nulos_max_eleita": pct_nulos, "segundos": round(time.time() - t, 1), "eleicao": eleicao.to_dicts(),
            "recomendacao": pp.resumo.group_by("recomendacao").len().sort("recomendacao").to_dicts(), "_pp": pp, "_prof": prof}


def main():
    lf_des, lf_oos = base("DES"), base("OOS")
    n = {p: lf.select(pl.len(), pl.col("target").sum()).collect().row(0) for p, lf in (("DES", lf_des), ("OOS", lf_oos))}
    padrao, cobertura = rodada(lf_des, lf_oos, 5.0), rodada(lf_des, lf_oos, 95.0)
    pp, prof = cobertura.pop("_pp"), cobertura.pop("_prof")
    for r in (padrao, cobertura):
        r.pop("_pp", None), r.pop("_prof", None)

    cols = ["ranking", "variavel", "tipo", "recomendacao", "motivo_recomendacao", "iv", "ks", "gini_woe", "gini_validacao",
            "gap_gini", "cv_iv", "psi_faixas_max", "poder_do_nulo", "pct_nulo", "monotonicidade", "suspeita_vazamento", "obs"]
    resumo = pp.resumo.select(cols)
    candidatas = resumo.filter(pl.col("recomendacao").is_in(["Selecionar", "Revisar"]))["variavel"].to_list()
    t = time.time()
    corr = correlate(lf_des, colunas=candidatas, profile_result=prof, metodos=("pearson", "cramer_v"), config=CorrelacaoConfig(seed=42))
    seg_corr = round(time.time() - t, 1)
    perfeitos = corr.pares.filter(pl.col("valor").abs() >= 0.999).select("var_1", "var_2", "metodo", "valor", "n_obs")

    dados = {
        "versoes": VERSOES, "amostra": {"arquivo": AMOSTRA.name, "DES": n["DES"], "OOS": n["OOS"],
                                         "variaveis": pp.resumo.height},   # avaliadas (sem metadados nem as PDs da V2)
        "rodadas": [padrao, cobertura],
        "top": resumo.sort("ranking").head(25).to_dicts(),
        "suspeitas": resumo.filter(pl.col("suspeita_vazamento")).sort("ranking").to_dicts(),
        "candidatas": len(candidatas), "segundos_correlacao": seg_corr,
        "pares_perfeitos": perfeitos.to_dicts(), "pares_altos": corr.pares_altos.height,
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(dados, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"gravado {SAIDA}: {len(candidatas)} candidatas, {len(dados['suspeitas'])} suspeitas, {perfeitos.height} pares perfeitos")


if __name__ == "__main__":
    main()
