"""
Constrói `v3/notebooks/20261022_triagem_data_profiler.ipynb` com nbformat (regra do kit).

    ~/.claude-local/venvs/data-science/Scripts/python v3/notebooks/_construtores/construir_triagem.py
"""

from pathlib import Path

import nbformat as nbf

DESTINO = Path(__file__).resolve().parents[1] / "20261022_triagem_data_profiler.ipynb"

MD_TOPO = """# V3 · Fase 3.1 — triagem com o `data_profiler` (skill `data-profiler`) na base inteira

> ~1,07 mi casos de 2019 (DES 749 mil + OOS 321 mil) × 1.232 features, dado materializado em parquet local (exportação da
> base da V2), saída local → **Polars** (backend do pacote) em lotes de colunas, porque o backend Spark monta uma agregação
> única com 16 estatísticas por coluna e não terminou em 95 min no Free Edition. | artefato: notebook

O que sai daqui vai para a modelagem: a lista de candidatas (`candidatas.json`) e a base reduzida (`base_candidatas/`).
O holdout de 2020 é exportado mas **não entra em nenhuma decisão** desta fase.

Configuração explícita: `pct_nulos_max_eleita=95` (nulo = sem registro no bureau; o padrão de 5% elegeria 9 de 194 no ensaio),
`persistir=False`. O poder preditivo é ajustado na **DES inteira** (sem `coluna_safra`): com safra de referência, o pacote tira os cortes
só da primeira safra, e 150 variáveis não têm dado em jan/2019 (apontamento do agente revisor). A estabilidade por safra fica no `profile`
e na etapa de PSI da seleção do Yggdrasil (fase 3.2)."""

CELULAS = [
    ("## 1. Imports", r'''import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

RAIZ = Path.cwd().resolve().parents[1]          # o notebook roda em v3/notebooks
sys.path.insert(0, str(RAIZ))
from v3.lib import kit
from v3.lib.extracao import extrai_para_parquet

VERSOES = kit.confere()
from data_profiler import CorrelacaoConfig, PoderPreditivoConfig, ProfileConfig, correlate, poder_preditivo, profile'''),

    ("## 2. Constantes e SQL de extração", r'''DIR_BASE = kit.DIR_DADOS / "base_v2_completa"
DIR_SAIDA = kit.DIR_DADOS / "fase_3_1"
DIR_DOC = RAIZ / "v3" / "documentacao" / "fase_3_1"
SQL_BASE = ("SELECT b.*, s.* EXCEPT (case_id, date_decision, MONTH, WEEK_NUM, target, periodo, particao) "
            "FROM workspace.tcc_gold.base_features b JOIN workspace.tcc_gold.dados_com_score s USING (case_id) ORDER BY b.case_id")

METADADOS = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "periodo", "particao", "safra"]
ECONOMICAS = ["st__credamount_770A", "st__annuity_780A", "st__pmtnum_254L", "st__eir_270L", "st__credtype_322L"]
SAFRA_REFERENCIA = "2019-01"
LOTE = 100                                       # colunas por chamada do data_profiler
TOP_REDUNDANCIA = 400                            # candidatas (por IV) que entram na correlação
CORR_MAX, CRAMER_MAX = 0.70, 0.50                # limites da skill para redundância
IV_SUSPEITO, AUC_SUSPEITO = 0.50, 0.85           # limites do pacote para vazamento por dado
SEMENTE = 20261022
CFG_PROFILE = ProfileConfig(persistir=False, pct_nulos_max_eleita=95.0)
CFG_PODER = PoderPreditivoConfig(metodo_binning="otimo", monotonicidade="auto", importancia_multivariada=False, seed=SEMENTE)'''),

    ("## 3. Funções auxiliares", r'''def com_safra(lf: pl.LazyFrame) -> pl.LazyFrame:
    """MONTH (AAAAMM) -> safra 'AAAA-MM', o formato que o data_profiler espera."""
    return lf.with_columns(pl.format("{}-{}", (pl.col("MONTH") // 100).cast(pl.String),
                                     (pl.col("MONTH") % 100).cast(pl.String).str.zfill(2)).alias("safra"))


def lotes(colunas: list, tamanho: int) -> list:
    return [colunas[i:i + tamanho] for i in range(0, len(colunas), tamanho)]


def familia(variavel: str) -> str:
    """Prefixo do conjunto + coluna de origem (ba__overdueamountmax2date_1142D__dias_desde_recente -> ba__overdueamountmax2date_1142D)."""
    return "__".join(variavel.split("__")[:2])'''),

    ("## 4. Extração e triagem", r'''inicio, tempos = time.time(), {}
extrai_para_parquet(SQL_BASE, DIR_BASE)                       # cache: só consulta o Databricks na primeira vez
lf_base = com_safra(pl.scan_parquet(DIR_BASE / "*.parquet"))
colunas = lf_base.collect_schema().names()
pds_v2 = [c for c in colunas if c.startswith(("pd_", "score_", "faixa_"))]
FEATURES = [c for c in colunas if c not in METADADOS and c not in pds_v2]
lf_des = lf_base.filter(pl.col("particao") == "DES")
lf_oos = lf_base.filter(pl.col("particao") == "OOS")

# 4.1 Profile e poder preditivo em lotes de colunas (estatísticas por variável não dependem das outras)
perfis, resumos, faixas, por_safra, cortes, psi_profile = [], [], [], [], {}, []
for k, lote in enumerate(lotes(FEATURES, LOTE)):
    t0 = time.time()
    cols = lote + ["target", "safra"]
    prof = profile(lf_des.select(cols), coluna_safra="safra", safra_referencia=SAFRA_REFERENCIA, target="target", config=CFG_PROFILE)
    pp = poder_preditivo(lf_des.select(lote + ["target"]), "target", df_validacao=lf_oos.select(lote + ["target"]),
                         profile_result=prof, config=CFG_PODER)       # cortes na DES inteira
    perfis.append(prof.resumo().with_columns(pl.lit(k).alias("lote")))
    resumos.append(pp.resumo)
    faixas.append(pp.faixas)
    por_safra.append(pp.por_safra)
    psi_profile.append(prof.psi)
    cortes.update(pp.cortes)
    tempos[f"lote_{k:02d}_s"] = round(time.time() - t0, 1)

resumo = (pl.concat(resumos, how="diagonal_relaxed")
          .sort("iv", descending=True, nulls_last=True)
          .with_columns(pl.int_range(1, pl.len() + 1).alias("ranking")))
tabela_faixas = pl.concat(faixas, how="diagonal_relaxed")
tabela_por_safra = pl.concat(por_safra, how="diagonal_relaxed")
tabela_psi = pl.concat(psi_profile, how="diagonal_relaxed")
eleicao = pl.concat(perfis, how="diagonal_relaxed").group_by("tipo", "variavel_eleita", "motivo").agg(pl.col("qtd").sum())
tempos["triagem_min"] = round((time.time() - inicio) / 60, 1)

# 4.2 Suspeita de vazamento: a regra do pacote marca por nome; aqui a evidência vem dos dados.
#     (a) limites do próprio pacote para vazamento por dado (IV > 0,5 ou AUC > 0,85);
#     (b) corte temporal: toda variável "dias desde" da base tem mínimo >= 1 (evento antes da decisão);
#     (c) a família da suspeita: as datas da mesma coluna de origem também ficam antes da decisão.
dias_desde = [c for c in FEATURES if "dias_desde" in c]
suspeitas = resumo.filter(pl.col("suspeita_vazamento"))
familias_susp = sorted({familia(v) for v in suspeitas["variavel"]})
datas_familia = [c for c in dias_desde if familia(c) in familias_susp]

# 4.3 Redundância entre as candidatas (Pearson, Spearman e V de Cramér na DES inteira)
candidatas_0 = resumo.filter(pl.col("recomendacao").is_in(["Selecionar", "Revisar"]))["variavel"].to_list()
top = candidatas_0[:TOP_REDUNDANCIA]
t0 = time.time()
corr = correlate(lf_des.select(top), colunas=top, metodos=("pearson", "spearman", "cramer_v"), config=CorrelacaoConfig(seed=SEMENTE))
tempos["correlacao_min"] = round((time.time() - t0) / 60, 1)
iv = dict(zip(resumo["variavel"], resumo["iv"]))
altos = corr.pares.filter(((pl.col("metodo").is_in(["pearson", "spearman", "eta", "ponto_bisserial"])) & (pl.col("valor").abs() > CORR_MAX))
                          | ((pl.col("metodo") == "cramer_v") & (pl.col("valor") > CRAMER_MAX)))
vizinhos = {}
for v1, v2, metodo, valor in altos.select("var_1", "var_2", "metodo", "valor").iter_rows():
    vizinhos.setdefault(v1, []).append((v2, metodo, valor))
    vizinhos.setdefault(v2, []).append((v1, metodo, valor))
# Guloso por IV: percorre do maior para o menor e só mantém a variável sem par alto com outra JÁ mantida — não forma cadeias
# (a que "ficou" num par nunca é removida depois). (apontamento do agente revisor)
mantidas, motivo_redundante = [], {}
for v in sorted(top, key=lambda v: -(iv.get(v) or 0)):
    conflito = [(o, m, x) for o, m, x in vizinhos.get(v, []) if o in mantidas]
    if conflito:
        o, m, x = max(conflito, key=lambda c: abs(c[2]))
        motivo_redundante[v] = f"{m} {x:.3f} com {o}"
    else:
        mantidas.append(v)
redundantes = set(top) - set(mantidas)

# 4.4 Uma única leitura de dados para as evidências: mínimos das datas e cobertura das suspeitas por partição
evid = (lf_base
        .group_by("particao")
        .agg([pl.col(c).min().alias(f"min__{c}") for c in dias_desde]
             + [pl.col(v).is_not_null().mean().alias(f"cob__{v}") for v in suspeitas["variavel"]]
             + [pl.len().alias("casos"), pl.col("target").sum().alias("maus")])
        .collect())
evid_2019 = evid.filter(pl.col("particao") != "OOT")          # o holdout não entra em nenhuma decisão
min_dias = {c: evid_2019[f"min__{c}"].min() for c in dias_desde}
violacoes = {c: m for c, m in min_dias.items() if m is not None and m < 1}
investigacao = (suspeitas
                .select("variavel", "iv", "auc_bruto", "auc_woe", "gini_woe", "gini_validacao", "gap_gini", "cv_iv", "psi_faixas_max", "obs")
                .with_columns(pl.col("variavel").map_elements(familia, return_dtype=pl.String).alias("familia"),
                              (pl.col("iv") < IV_SUSPEITO).alias("iv_abaixo_limite"),
                              # AUC do pacote já vem orientada (>= 0,5) e em 0–1; a regra dele olha a bruta e a do WoE
                              (pl.max_horizontal(pl.col("auc_bruto").fill_null(0), pl.col("auc_woe").fill_null(0)) < AUC_SUSPEITO).alias("auc_abaixo_limite"))
                .with_columns((pl.col("iv_abaixo_limite") & pl.col("auc_abaixo_limite") & pl.lit(not violacoes)).alias("liberada")))
nao_liberadas = investigacao.filter(~pl.col("liberada"))["variavel"].to_list()

# 4.5 Lista final e base reduzida para a modelagem (todas as partições; holdout só é usado na avaliação final)
CANDIDATAS = [v for v in top if v not in redundantes and v not in nao_liberadas]   # só as avaliadas na redundância (top por IV)
DIR_SAIDA.mkdir(parents=True, exist_ok=True)
colunas_modelagem = list(dict.fromkeys(METADADOS + CANDIDATAS + [c for c in ECONOMICAS if c in colunas] + pds_v2))
lf_base.select(colunas_modelagem).sink_parquet(DIR_SAIDA / "base_candidatas.parquet")
(DIR_SAIDA / "candidatas.json").write_text(json.dumps({"candidatas": CANDIDATAS, "versoes": VERSOES}, ensure_ascii=False, indent=1), encoding="utf-8")
(DIR_SAIDA / "cortes.json").write_text(json.dumps(cortes, ensure_ascii=False, default=str), encoding="utf-8")
for nome, tab in (("resumo", resumo), ("faixas", tabela_faixas), ("por_safra", tabela_por_safra), ("psi_profile", tabela_psi), ("pares", corr.pares)):
    tab.write_parquet(DIR_SAIDA / f"{nome}.parquet")

DIR_DOC.mkdir(parents=True, exist_ok=True)
(DIR_DOC / "triagem.json").write_text(json.dumps({
    "versoes": VERSOES, "tempos": tempos, "n_features": len(FEATURES), "lote": LOTE,
    "particoes": evid.select("particao", "casos", "maus").sort("particao").to_dicts(),
    "eleicao": eleicao.sort("qtd", descending=True).to_dicts(),
    "recomendacao": resumo.group_by("recomendacao").len().sort("recomendacao").to_dicts(),
    "classificacao_iv": resumo.group_by("classificacao_iv").len().sort("len", descending=True).to_dicts(),
    "por_conjunto": resumo.with_columns(pl.col("variavel").str.split("__").list.first().alias("conjunto"))
                          .group_by("conjunto").agg(pl.len().alias("features"),
                                                    pl.col("recomendacao").is_in(["Selecionar", "Revisar"]).sum().alias("candidatas"),
                                                    pl.col("iv").max().alias("iv_max")).sort("features", descending=True).to_dicts(),
    "top": resumo.head(40).drop("obs", strict=False).to_dicts(),
    "suspeitas": investigacao.to_dicts(), "familias_suspeitas": familias_susp, "datas_das_familias": len(datas_familia),
    "dias_desde": {"colunas": len(dias_desde), "minimo_geral": min((m for m in min_dias.values() if m is not None), default=None),
                   "violacoes": violacoes},
    "redundancia": {"avaliadas": len(top), "pares_altos": altos.height, "removidas": len(redundantes),
                    "exemplos": [{"variavel": v, "motivo": m} for v, m in list(motivo_redundante.items())[:40]],
                    "vif_max": float(corr.vif["vif"].max()) if corr.vif is not None and corr.vif.height else None},
    "candidatas_iniciais": len(candidatas_0), "candidatas_finais": len(CANDIDATAS), "nao_liberadas": nao_liberadas,
    "colunas_base_modelagem": len(colunas_modelagem), "minutos_total": round((time.time() - inicio) / 60, 1),
}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
resumo.group_by("recomendacao").len()'''),

    ("## 5. Validações", r'''assert int(evid["casos"].sum()) == 1_526_659 and int(evid["maus"].sum()) == 47_994, "base exportada não bate com a spine da V2"
assert set(evid["particao"]) == {"DES", "OOS", "OOT"}, "partições inesperadas"
assert resumo["variavel"].is_unique().all(), "variável repetida entre lotes"
assert set(resumo["variavel"]) <= set(FEATURES), "resumo com variável que não é feature"
assert resumo.height > 0.9 * len(FEATURES), f"poder preditivo avaliou só {resumo.height} de {len(FEATURES)} features"
assert not violacoes, f"variável 'dias desde' com evento na decisão ou depois: {violacoes}"
assert len(CANDIDATAS) > 25, "menos candidatas que variáveis do scorecard da V2: conferir a eleição"
assert not set(CANDIDATAS) & set(METADADOS + pds_v2), "metadado ou PD da V2 entrou como candidata"
assert all(v in iv for v in CANDIDATAS), "candidata sem IV"
assert not altos.filter(pl.col("var_1").is_in(CANDIDATAS) & pl.col("var_2").is_in(CANDIDATAS)).height, "par redundante entre as candidatas finais"
assert all(any(o in mantidas for o, _, _ in vizinhos[v]) for v in redundantes), "variável removida sem par mantido"'''),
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
