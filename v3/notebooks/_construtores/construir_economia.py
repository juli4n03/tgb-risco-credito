"""
Constrói `v3/notebooks/20261022_economia_credito.ipynb` com nbformat (regra do kit).

    ~/.claude-local/venvs/data-science/Scripts/python v3/notebooks/_construtores/construir_economia.py
"""

from pathlib import Path

import nbformat as nbf

DESTINO = Path(__file__).resolve().parents[1] / "20261022_economia_credito.ipynb"

MD_TOPO = """# V3 · Fase 3.3 — economia de crédito e política (skill `analise-credito` + `credit_analytics`)

> ~456 mil contratos do holdout de 2020, dado materializado em parquet local (saídas das fases 3.1 e 3.2), saída local →
> **Polars** porque é agregação por faixa sobre uma base que cabe na memória. | artefato: notebook

Cadeia da skill: **PD → perda esperada em valor → margem unitária em NPV → corte por faixa → swap entre políticas**.

- Moeda: unidades monetárias da base (u.m.); o Kaggle não informa a moeda.
- **Premissas** (a base não traz custos): hurdle, funding, imposto e LGD em `PREMISSAS`, todas no tornado. Os parâmetros
  padrão do `credit_analytics` são de outra operação (CDC Lojas) e não são usados; a perda do `contract_pnl` também não
  (multiplicador calibrado para outra carteira) — a P&L vem de `v3/lib/economia.py`, testada contra o pacote.
- **Corte decidido pela perda esperada** (forward, PD do modelo, sem olhar o target) e **conferido pela perda realizada**
  (backtest, target do holdout). Toda tabela diz qual das duas é.
- Faixas: decis de PD com cortes fixados em **DES** (V2) e os ratings do Yggdrasil (V3); **faixa 1 = pior**.
- Fora da conta de parcelas: **todo o rotativo (REL)** — parcela × prazo não é o total do contrato no rotativo (em 16% dos REL
  ela fica abaixo do principal) — e contratos sem prazo ou parcela; a fatia é reportada (`credito.md`)."""

CELULAS = [
    ("## 1. Imports", r'''import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

RAIZ = Path.cwd().resolve().parents[1]          # o notebook roda em v3/notebooks
sys.path.insert(0, str(RAIZ))
from v3.lib import kit
from v3.lib.economia import Premissas, pnl_contratos, swap

VERSOES = kit.confere()
from credit_analytics.policy import find_cutoff, sensitivity_tornado
from credit_analytics.policy.core import _band_aggregate'''),

    ("## 2. Constantes", r'''ARQ_HOLDOUT = kit.DIR_DADOS / "fase_3_2" / "holdout_pontuado.parquet"
ARQ_BASE = kit.DIR_DADOS / "fase_3_1" / "base_candidatas.parquet"
DIR_DOC = RAIZ / "v3" / "documentacao" / "fase_3_3"

# Premissas (ao mês); base escolhida para crédito ao consumo, sensibilidade obrigatória no tornado
PREMISSAS = Premissas(hurdle_am=0.010, funding_am=0.006, imposto=0.0, lgd=0.75, minimo_faixa=100)
CHOQUES = {"discount_rate": (0.005, 0.015), "base_funding_rate": (0.003, 0.010), "tax_rate": (0.0, 0.10)}
CHOQUE_LGD = (0.50, 1.00)

POLITICAS = {   # nome: (coluna de PD, como formar as faixas)
    "V2 · scorecard (@champion)": ("pd_scorecard", "decil_des"),
    "V2 · XGBoost monotônico (@challenger)": ("pd_xgboost_mono", "decil_des"),
    "V3 · scorecard WoE (Yggdrasil)": ("pd_v3_scorecard", "rating"),
}
CAMPEA, DESAFIANTE = "V2 · scorecard (@champion)", "V2 · XGBoost monotônico (@challenger)"
RECUSA_APETITE = 0.10        # política de apetite: cada modelo recusa os 10% de maior PD (mesma taxa de aprovação para todos)
CONTRATO = ["st__credamount_770A", "st__annuity_780A", "st__pmtnum_254L"]'''),

    ("## 3. Funções auxiliares", r'''def faixa_decil(pd_col: str, cortes: list) -> pl.Expr:
    """Decil de PD com cortes de DES; faixa 1 = pior (PD mais alta), 10 = melhor."""
    return (10 - pl.col(pd_col).cut(cortes, labels=[str(i) for i in range(10)]).cast(pl.String).cast(pl.Int32)).alias(f"faixa__{pd_col}")


def faixa_rating(df: pl.DataFrame) -> pl.Expr:
    """Ratings do Yggdrasil ordenados pela PD média (a menor PD vira a faixa mais alta = melhor)."""
    ordem = df.group_by("rating_v3_scorecard").agg(pl.col("pd_v3_scorecard").mean()).sort("pd_v3_scorecard", descending=True)
    mapa = {r: i + 1 for i, r in enumerate(ordem["rating_v3_scorecard"])}
    return pl.col("rating_v3_scorecard").replace_strict(mapa, return_dtype=pl.Int32).alias("faixa__pd_v3_scorecard")


def politica(df: pl.DataFrame, pd_col: str, prem: Premissas) -> tuple:
    """Corte pela perda ESPERADA (forward): margem relativa por faixa com a PD do modelo; aprova faixa > corte."""
    faixa = f"faixa__{pd_col}"
    tabela_fwd = _band_aggregate(pnl_contratos(df, prem, perda_por=pd_col), [faixa], "target", prem.minimo_faixa)
    corte = find_cutoff(tabela_fwd, band_col=faixa)
    aprova = pl.col(faixa) > (corte if corte is not None else 0)
    return tabela_fwd, corte, aprova


def resultado_realizado(pnl_bt: pl.DataFrame, aprova: pl.Expr) -> dict:
    """Backtest (target realizado) da carteira aprovada."""
    a = pnl_bt.filter(aprova)
    return {"aprovados": a.height, "taxa_aprovacao": a.height / pnl_bt.height, "taxa_maus_aprovados": float(a["target"].mean()),
            "margem_total": float(a["unit_cash_margin"].sum()), "margem_por_contrato": float(a["unit_cash_margin"].mean()),
            "margem_relativa": float(a["unit_cash_margin"].sum() / a["original_total_contract_amount"].sum())}


def aprova_apetite(df: pl.DataFrame, pd_col: str) -> pl.Expr:
    """Política de apetite: recusa os RECUSA_APETITE de maior PD do próprio modelo (só a PD decide; o target não entra).

    Posição, não quantil, para todos aprovarem exatamente o mesmo número; empates de PD são desempatados por HASH do case_id
    (regra do empresa.md), nunca pela ordem das linhas — a ordem de case_id não é aleatória (apontamento do agente revisor)."""
    posicao = pl.int_range(pl.len()).sort_by(pl.col(pd_col), pl.col("case_id").hash(7)).arg_sort()
    return posicao < int(round(df.height * (1 - RECUSA_APETITE)))


def ganho_swap(df: pl.DataFrame, prem: Premissas, nome_b: str = DESAFIANTE) -> float:
    """Ganho realizado (backtest) de trocar a política de apetite da campeã pela do modelo `nome_b`, sob `prem`."""
    pnl = pnl_contratos(df, prem, perda_por="target").with_columns(aprova_apetite(df, POLITICAS[CAMPEA][0]).alias("aprova_a"),
                                                                  aprova_apetite(df, POLITICAS[nome_b][0]).alias("aprova_b"))
    t = swap(pnl, "aprova_a", "aprova_b", "A", "B")
    so = lambda q: t.filter(pl.col("swap_set") == q)["total_margin"].sum()  # noqa: E731
    return float(so("só B aprova") - so("só A aprova"))


def lgd_equilibrio(df: pl.DataFrame, prem: Premissas, pd_col: str) -> pl.DataFrame:
    """LGD em que a margem da faixa zera (forward): (receita − funding) ÷ (PD × EAD). Acima dela, a faixa dá prejuízo."""
    faixa = f"faixa__{pd_col}"
    return (pnl_contratos(df, prem, perda_por=pd_col)
            .group_by(faixa)
            .agg(pl.len().alias("contratos"), pl.col(pd_col).mean().alias("pd_media"),
                 ((pl.col("interest_revenue_npv") - pl.col("funding_cost_npv")).sum()
                  / (pl.col(pd_col) * pl.col("original_total_contract_amount")).sum()).alias("lgd_equilibrio"))
            .sort(faixa))'''),

    ("## 4. Extração e análise", r'''df_holdout = pl.read_parquet(ARQ_HOLDOUT)
pds_des = pl.read_parquet(ARQ_BASE, columns=["particao"] + [p for p, f in POLITICAS.values() if f == "decil_des"]).filter(pl.col("particao") == "DES")
cortes_des = {p: [float(x) for x in np.quantile(pds_des[p].to_numpy(), np.linspace(0.1, 0.9, 9))]
              for p, f in POLITICAS.values() if f == "decil_des"}

com_contrato = (pl.all_horizontal([pl.col(c).is_not_null() for c in CONTRATO]) & (pl.col("st__pmtnum_254L") > 0)
                & (pl.col("st__credamount_770A") > 0) & (pl.col("st__credtype_322L") != "REL"))   # rotativo fora da conta de parcelas
fora = df_holdout.filter(~com_contrato).group_by("st__credtype_322L").agg(pl.len().alias("contratos"), pl.col("target").mean().alias("taxa_maus"))
df = df_holdout.filter(com_contrato)
df = df.with_columns(*[faixa_decil(p, cortes_des[p]) for p in cortes_des], faixa_rating(df))

# 4.1 Por política: tabela forward (decide), corte, e o realizado (backtest) da carteira aprovada
pnl_bt = pnl_contratos(df, PREMISSAS, perda_por="target")
politicas, aprovacoes = {}, {}
for nome, (pd_col, _) in POLITICAS.items():
    tabela_fwd, corte, aprova = politica(df, pd_col, PREMISSAS)
    tabela_bt = _band_aggregate(pnl_bt, [f"faixa__{pd_col}"], "target", PREMISSAS.minimo_faixa)
    aprovacoes[nome] = aprova
    politicas[nome] = {"pd": pd_col, "corte": corte, "aprova_faixa_maior_que": corte, "forward": tabela_fwd.to_dicts(),
                       "backtest": tabela_bt.to_dicts(), "realizado": resultado_realizado(pnl_bt, aprova),
                       "sem_politica": resultado_realizado(pnl_bt, pl.lit(True))}

# 4.2 Corte econômico x apetite. Com as premissas-base nenhuma faixa dá prejuízo, então o corte econômico aprova todos e o
#     swap entre modelos é zero. A pergunta "trocar de modelo ganha dinheiro?" é respondida com a MESMA taxa de aprovação:
#     cada modelo recusa os seus 10% de maior PD (política de apetite) e o swap mede o que muda.
equilibrio = {nome: lgd_equilibrio(df, PREMISSAS, pd_col).to_dicts() for nome, (pd_col, _) in POLITICAS.items()}
apetite = {nome: resultado_realizado(pnl_bt, aprova_apetite(df, pd_col)) for nome, (pd_col, _) in POLITICAS.items()}
pnl_swap = pnl_bt.with_columns(*[aprova_apetite(df, pd_col).alias(f"aprova__{i}") for i, (pd_col, _) in enumerate(POLITICAS.values())])
nomes = list(POLITICAS)
swaps = {}
for i_b in (1, 2):
    t = swap(pnl_swap, "aprova__0", f"aprova__{i_b}", "A", "B", pd_col=POLITICAS[nomes[i_b]][0])
    so = lambda q: t.filter(pl.col("swap_set") == q)["total_margin"].sum()  # noqa: E731
    swaps[f"{nomes[0]} → {nomes[i_b]}"] = {"tabela": t.to_dicts(), "ganho": float(so("só B aprova") - so("só A aprova"))}

# 4.3 Mix: margem realizada por tipo de crédito, com e sem a política campeã
mix = (pnl_bt.with_columns(aprovacoes[CAMPEA].alias("aprovado"))
       .group_by("st__credtype_322L", "aprovado")
       .agg(pl.len().alias("contratos"), pl.col("target").mean().alias("taxa_maus"),
            pl.col("original_total_contract_amount").mean().alias("ticket_medio"),
            pl.col("unit_cash_margin").sum().alias("margem_total"),
            (pl.col("unit_cash_margin").sum() / pl.col("original_total_contract_amount").sum()).alias("margem_relativa"))
       .sort("st__credtype_322L", "aprovado"))

# 4.4 Tornado (credit_analytics): ganho da troca campeã → desafiante (apetite 90%) sob cada premissa; LGD fora do Params do pacote
tornado = sensitivity_tornado(lambda p: ganho_swap(df, replace(PREMISSAS, hurdle_am=p.discount_rate, funding_am=p.base_funding_rate,
                                                                 imposto=p.tax_rate)),
                              shocks=CHOQUES, params=PREMISSAS.params())
lgd_baixo, lgd_alto = (ganho_swap(df, replace(PREMISSAS, lgd=v)) for v in CHOQUE_LGD)
base = ganho_swap(df, PREMISSAS)
tornado = pl.concat([tornado, pl.DataFrame({"parameter": ["lgd"], "low_value": [CHOQUE_LGD[0]], "high_value": [CHOQUE_LGD[1]],
                                            "result_low": [lgd_baixo], "result_high": [lgd_alto], "delta_low": [lgd_baixo - base],
                                            "delta_high": [lgd_alto - base], "swing": [abs(lgd_alto - lgd_baixo)], "base": [base]})],
                    how="diagonal_relaxed").sort("swing", descending=True)
inverte = tornado.filter((pl.col("result_low") * pl.lit(base) < 0) | (pl.col("result_high") * pl.lit(base) < 0))["parameter"].to_list()

DIR_DOC.mkdir(parents=True, exist_ok=True)
(DIR_DOC / "economia.json").write_text(json.dumps({
    "versoes": VERSOES, "premissas": PREMISSAS.__dict__, "choques": {**CHOQUES, "lgd": CHOQUE_LGD},
    "holdout": {"contratos": df_holdout.height, "com_contrato": df.height, "fora_da_conta": fora.to_dicts()},
    "politicas": politicas, "lgd_equilibrio": equilibrio, "recusa_apetite": RECUSA_APETITE, "apetite": apetite,
    "swaps": swaps, "mix_campea": mix.to_dicts(),
    "tornado": tornado.to_dicts(), "ganho_base": base, "premissas_que_invertem": inverte,
}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
pl.DataFrame([{"politica": n, "corte_economico": politicas[n]["corte"], **a} for n, a in apetite.items()])'''),

    ("## 5. Validações", r'''assert df_holdout["case_id"].is_unique().all(), "holdout com case_id repetido"
assert df.height + int(fora["contratos"].sum()) == df_holdout.height, "filtro de contrato perdeu ou duplicou linhas"
assert df.height / df_holdout.height > 0.85, "mais de 15% do holdout fora da conta de parcelas: conferir o filtro"
for nome, (pd_col, _) in POLITICAS.items():
    f = df[f"faixa__{pd_col}"]
    assert f.null_count() == 0 and f.min() >= 1, f"{nome}: contrato sem faixa"
    bt = politicas[nome]["backtest"]
    taxas = [b["actual_unit_risk"] for b in sorted(bt, key=lambda b: b[f"faixa__{pd_col}"])]
    assert taxas[0] > taxas[-1], f"{nome}: a faixa 1 deveria ter mais maus que a melhor (direção da escala)"
    n_faixas = df[f"faixa__{pd_col}"].n_unique()        # _band_aggregate descarta faixa <= mínimo sem avisar
    assert len(bt) == n_faixas and len(politicas[nome]["forward"]) == n_faixas, f"{nome}: faixa descartada pelo mínimo de contratos"
assert abs(pnl_bt["unit_cash_margin"].sum() - sum(r["total_margin"] for r in swaps[f"{nomes[0]} → {nomes[1]}"]["tabela"])) < 1e-3 * abs(pnl_bt["unit_cash_margin"].sum()), "quadrantes do swap não somam a base"
assert tornado.height == len(CHOQUES) + 1, "tornado sem todas as premissas"
assert len({a["aprovados"] for a in apetite.values()}) == 1, "políticas de apetite com números de aprovados diferentes"
assert abs(next(iter(apetite.values()))["taxa_aprovacao"] - (1 - RECUSA_APETITE)) < 1e-4, "política de apetite fora da taxa alvo"
assert df.filter(pl.col("st__credtype_322L") == "REL").is_empty(), "rotativo entrou na conta de parcelas"
assert all(e["lgd_equilibrio"] > 0 for eq in equilibrio.values() for e in eq), "LGD de equilíbrio negativa: receita menor que funding"'''),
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
