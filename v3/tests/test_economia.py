"""
A P&L da V3 (`v3/lib/economia.py`) precisa bater com as primitivas do credit_analytics (pmt, annuity_factor, funding_cost)
e, com o mesmo multiplicador de perda, com o próprio `contract_pnl`.

    ~/.claude-local/venvs/data-science/Scripts/python -m pytest v3/tests -q
"""

import sys
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from credit_analytics.policy.core import _band_aggregate, find_cutoff
from credit_analytics.unit_economics.core import annuity_factor, contract_pnl, funding_cost, pmt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.lib.economia import Premissas, pnl_contratos, swap  # noqa: E402

PREM = Premissas(hurdle_am=0.012, funding_am=0.008, imposto=0.05, lgd=0.6)


def _contrato(principal=10_000.0, n=24, taxa_anual=0.30, pd=0.04):
    parcela = pmt(principal, taxa_anual / 12, n)
    return pl.DataFrame({"case_id": [1], "st__credamount_770A": [principal], "st__annuity_780A": [parcela],
                         "st__pmtnum_254L": [n], "pd": [pd], "target": [0]})


def test_componentes_batem_com_as_primitivas():
    df = _contrato()
    r = pnl_contratos(df, PREM, perda_por="pd").row(0, named=True)
    p, n = 10_000.0, 24
    total = pmt(p, 0.30 / 12, n) * n
    af = annuity_factor(n, PREM.hurdle_am)
    assert r["original_total_contract_amount"] == pytest.approx(total)
    assert r["interest_revenue_npv"] == pytest.approx((total - p) * (1 - PREM.imposto) / n * af)
    assert r["funding_cost_npv"] == pytest.approx(funding_cost(p, n, PREM.params()) / n * af)
    assert r["contract_risk_loss"] == pytest.approx(0.04 * PREM.lgd * total)
    assert r["unit_cash_margin_rate"] == pytest.approx(r["unit_cash_margin"] / total)


def test_receita_e_funding_iguais_ao_contract_pnl():
    """Sem a perda (PD = 0), a nossa P&L e o contract_pnl do pacote têm de coincidir."""
    df = _contrato(pd=0.0)
    nosso = pnl_contratos(df, PREM, perda_por="pd").row(0, named=True)
    base_pacote = pl.DataFrame({
        "contract_id": [1], "gh_masterscale": [10], "original_total_contract_amount": [nosso["original_total_contract_amount"]],
        "products_contract_amount": [10_000.0], "services_contract_amount": [0.0], "services_technical_cost_amount": [0.0],
        "original_number_of_installments": [24], "pd": [0.0]})
    pacote = contract_pnl(base_pacote, loss_driver="pd", params=PREM.params()).row(0, named=True)
    for col in ("interest_revenue_npv", "funding_cost_npv", "unit_cash_margin", "unit_cash_margin_rate"):
        assert nosso[col] == pytest.approx(pacote[col]), col


def test_faixa_e_corte_com_funcoes_do_pacote():
    linhas = []
    for faixa, pd_ in enumerate([0.30, 0.15, 0.05, 0.01], start=1):   # faixa 1 = pior
        for k in range(150):
            linhas.append({"case_id": faixa * 1000 + k, "faixa": faixa, "st__credamount_770A": 5_000.0,
                           "st__annuity_780A": pmt(5_000.0, 0.30 / 12, 12), "st__pmtnum_254L": 12, "pd": pd_, "target": 0})
    pnl = pnl_contratos(pl.DataFrame(linhas), PREM, perda_por="pd")
    tabela = _band_aggregate(pnl, ["faixa"], "target", PREM.minimo_faixa)
    assert tabela["unit_cash_margin_rate"].is_sorted(), "margem relativa deveria crescer com a faixa"
    assert find_cutoff(tabela, band_col="faixa") == 2      # faixas 1 e 2 negativas -> aprovar faixa >= 3


def test_swap_soma_os_quadrantes():
    df = pl.concat([_contrato(pd=0.02), _contrato(pd=0.20).with_columns(pl.lit(2, dtype=pl.Int64).alias("case_id"))])
    pnl = pnl_contratos(df, PREM, perda_por="pd").with_columns(pl.Series("a", [True, True]), pl.Series("b", [True, False]))
    t = swap(pnl, "a", "b", "A", "B", pd_col="pd")
    assert t["total_contratos"].sum() == 2
    assert t.filter(pl.col("swap_set") == "só A aprova")["total_margin"].item() == pytest.approx(pnl["unit_cash_margin"][1])


def test_premissas_viram_params_sem_spread():
    pr = PREM.params()
    assert pr.funding_rate == pytest.approx(PREM.funding_am) and pr.discount_rate == PREM.hurdle_am
    assert replace(pr, tax_rate=0.1).tax_rate == 0.1
