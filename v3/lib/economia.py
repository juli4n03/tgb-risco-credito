"""
P&L unitária por contrato da Home Credit no schema do `credit_analytics.unit_economics.contract_pnl`.

Por que não chamar `contract_pnl` direto: a perda de risco dele usa o multiplicador de baixa calibrado para outra operação
(CDC Lojas, faixas 1–20: `0,1459 + 0,0743·gh + 0,1157·n …`), que não vale aqui. O resto da conta é a mesma, linha a linha:

    receita de juros em NPV = (total do contrato − principal) · (1 − imposto) / n · fator de anuidade(n, hurdle)
    funding em NPV          = (PMT(principal, funding, n) · n − principal) / n · fator de anuidade(n, hurdle)   (empréstimo espelho)
    perda de risco          = PD (ou target, no backtest) · LGD · EAD,   EAD = total do contrato com juros = parcela · n
    margem                  = receita − perda − funding;   métrica de corte = margem ÷ total do contrato

As colunas de saída têm os nomes do `contract_pnl`, então a agregação por faixa (`policy.core._band_aggregate`) e o
`find_cutoff` do pacote funcionam sem adaptação. Regras da skill `analise-credito`: EAD com juros, funding como empréstimo
espelho, hurdle ≠ funding, margem relativa como métrica de corte, mínimo de 100 casos por faixa.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from credit_analytics.params import Params


@dataclass(frozen=True)
class Premissas:
    """Premissas econômicas da Home Credit (nenhuma vem da base; todas entram no tornado)."""
    hurdle_am: float          # taxa de desconto ao mês
    funding_am: float         # custo de captação ao mês
    imposto: float            # sobre a receita de juros
    lgd: float                # perda dado o default, sobre a EAD
    minimo_faixa: int = 100

    def params(self) -> Params:
        """No `Params` do pacote: funding sem spread (já é a taxa efetiva)."""
        return Params(discount_rate=self.hurdle_am, base_funding_rate=self.funding_am, funding_spread=1.0,
                      tax_rate=self.imposto, min_group_size=self.minimo_faixa)


def pnl_contratos(df: pl.DataFrame, premissas: Premissas, perda_por: str, principal: str = "st__credamount_770A",
                  parcela: str = "st__annuity_780A", n_parcelas: str = "st__pmtnum_254L") -> pl.DataFrame:
    """Uma linha por contrato com receita, funding, perda e margem em NPV (colunas do `contract_pnl`).

    `perda_por`: coluna de PD (forward, perda esperada) ou o target (backtest, perda realizada) — diga qual.
    Contratos sem prazo (REL, rotativo) não cabem na conta de parcelas: filtre antes e reporte a fatia.
    """
    i, f, tax, lgd = premissas.hurdle_am, premissas.funding_am, premissas.imposto, premissas.lgd
    n = pl.col(n_parcelas).cast(pl.Float64)
    p = pl.col(principal).cast(pl.Float64)
    total = pl.col(parcela).cast(pl.Float64) * n
    fator_anuidade = (1 - (1 + i) ** (-n)) / i if i else n
    pmt_funding = p * ((1 + f) ** n * f) / ((1 + f) ** n - 1) if f else p / n
    return df.with_columns(
        total.alias("original_total_contract_amount"),
        p.alias("products_contract_amount"),
        pl.lit(0.0).alias("services_contract_amount"),
        pl.lit(0.0).alias("services_revenue"),
        fator_anuidade.alias("npv_constant"),
    ).with_columns(
        (pl.col("original_total_contract_amount") - p).alias("gross_interest"),
    ).with_columns(
        (pl.col("gross_interest") * (1 - tax)).alias("total_interest_revenue"),
        (pmt_funding * n - p).alias("agg_funding_cost"),
    ).with_columns(
        (pl.col("total_interest_revenue") / n * pl.col("npv_constant")).alias("interest_revenue_npv"),
        (pl.col("agg_funding_cost") / n * pl.col("npv_constant")).alias("funding_cost_npv"),
        (pl.col(perda_por) * lgd * pl.col("original_total_contract_amount")).alias("contract_risk_loss"),
    ).with_columns(
        (pl.col("interest_revenue_npv") - pl.col("contract_risk_loss") - pl.col("funding_cost_npv")).alias("unit_cash_margin"),
    ).with_columns(
        pl.col("unit_cash_margin").alias("unit_cash_margin_com_serv"),
        (pl.col("unit_cash_margin") / pl.col("original_total_contract_amount")).alias("unit_cash_margin_rate"),
    )


def swap(pnl: pl.DataFrame, aprova_a: str, aprova_b: str, rotulo_a: str, rotulo_b: str, target: str = "target",
         pd_col: str | None = None) -> pl.DataFrame:
    """Swap set entre duas políticas — mesma tabela do `credit_analytics.policy.swap_quadrants`, sobre esta P&L.

    ganho da troca A → B = Σ margem(só B aprova) − Σ margem(só A aprova).
    """
    a, b = pl.col(aprova_a).cast(pl.Boolean), pl.col(aprova_b).cast(pl.Boolean)
    t = pl.col("original_total_contract_amount")
    return (
        pnl.with_columns(
            pl.when(a & b).then(pl.lit("ambos aprovam"))
            .when(a & ~b).then(pl.lit(f"só {rotulo_a} aprova"))
            .when(~a & b).then(pl.lit(f"só {rotulo_b} aprova"))
            .otherwise(pl.lit("ambos recusam")).alias("swap_set"))
        .group_by("swap_set")
        .agg(pl.len().alias("total_contratos"), (pl.len() / pnl.height).alias("pct_base"),
             pl.col(target).mean().alias("default_rate"),
             (pl.col(pd_col).mean() if pd_col else pl.lit(None, dtype=pl.Float64)).alias("avg_pd"),
             t.mean().alias("avg_ticket"),
             pl.col("interest_revenue_npv").sum().alias("total_interest_revenue"),
             pl.col("contract_risk_loss").sum().alias("total_risk_loss"),
             pl.col("funding_cost_npv").sum().alias("total_funding_cost"),
             pl.col("unit_cash_margin").sum().alias("total_margin"),
             pl.col("unit_cash_margin").mean().alias("avg_unit_cash_margin"))
        .with_columns((pl.col("avg_unit_cash_margin") / pl.col("avg_ticket")).alias("unit_cash_margin_rate"))
        .sort("swap_set")
    )
