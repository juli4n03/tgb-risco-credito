"""
Métricas de risco de crédito do TCC.

`discrimination`, `psi` e `calibration_table` seguem **as mesmas definições** de
`credit_analytics.risk` (repositório juli4n03/credit-analytics): AUC por Mann-Whitney com ranks médios,
Gini = 2·AUC − 1, KS = max|F_maus − F_bons|; PSI com faixas pelos decis da referência, extremos ±inf,
piso de 1e-6 e `ln`; calibração com IC normal de 1,96. O pacote não é instalado aqui porque é privado
e traz contexto de empresa nas docstrings; as fórmulas foram reescritas com o mesmo formato de
documentação (O que mede / Como ler / Armadilhas / Pergunta de comitê).

Os complementos (`bootstrap_ci`, `calibration_slope_intercept`, `hosmer_lemeshow`) atendem às regras da
skill `data-science` (incerteza com bootstrap, slope ≈ 1 e intercept ≈ 0). `estabilidade_competicao` é a
métrica oficial da competição Home Credit (Gini por semana).

Convenção do projeto: **PD maior = mais risco**; **score maior = menor risco**. Toda tabela diz a direção.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import polars as pl
from scipy import stats


def _pl(df) -> pl.DataFrame:
    return df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)


def discrimination(df, score_col: str = "pd", target: str = "target") -> Dict[str, float]:
    """KS, AUC e Gini do score contra o target.

    O que mede
        Capacidade de ordenar bons e maus (não de acertar o nível da PD).

    Como ler
        AUC 0,5 = aleatório; Gini = 2·AUC − 1. KS é a maior distância entre as acumuladas de maus
        e de bons. Em crédito de varejo, Gini de 0,3 a 0,6 é a faixa usual.

    Como é construída
        AUC por Mann-Whitney com ranks médios (empates contam meio); KS pelas acumuladas na ordem
        do score.

    Armadilhas
        `score_col` precisa crescer com o risco (PD). Score de pontos (maior = melhor) dá AUC < 0,5:
        passe a PD ou o score com sinal trocado.

    Pergunta de comitê
        "O modelo ordena?" Responde esta função. "A PD está certa?" é `calibration_table`.
    """
    d = _pl(df).select(score_col, target).drop_nulls()
    s, y = d[score_col].to_numpy().astype(float), d[target].to_numpy().astype(int)
    n_maus, n_bons = int(y.sum()), int(len(y) - y.sum())
    ranks = stats.rankdata(s, method="average")
    auc = (ranks[y == 1].sum() - n_maus * (n_maus + 1) / 2) / (n_maus * n_bons)
    ordem = np.argsort(s, kind="mergesort")
    so, yo = s[ordem], y[ordem]
    # KS só nas fronteiras entre valores distintos: dentro de um bloco de empates a ordem é arbitrária
    fim = np.r_[np.flatnonzero(np.diff(so)), len(so) - 1]
    ks = float(np.max(np.abs((np.cumsum(yo) / n_maus - np.cumsum(1 - yo) / n_bons)[fim])))
    return {"auc": float(auc), "gini": float(2 * auc - 1), "ks": ks, "n": int(len(y)), "bad_rate": n_maus / len(y)}


def psi(expected, actual, score_col: str = "pd", bins: int = 10) -> dict:
    """Population Stability Index entre duas populações de score.

    O que mede
        Quanto a distribuição do score mudou entre a referência (`expected`, ex.: DES) e outra
        população (`actual`, ex.: OOT).

    Como ler
        < 0,10 estável; 0,10–0,25 atenção; > 0,25 mudança de população.

    Como é construída
        Faixas pelos decis da referência, extremos ±inf; `PSI = Σ (a_i − e_i)·ln(a_i / e_i)`, com piso
        de 1e-6 nas participações.

    Armadilhas
        `ln`, não `log10`. Com muitos empates (score em degraus), decis repetidos colapsam faixas.

    Pergunta de comitê
        "O risco mudou pelo modelo ou pela população?" O PSI responde a segunda parte.
    """
    e = _pl(expected)[score_col].drop_nulls().to_numpy().astype(float)
    a = _pl(actual)[score_col].drop_nulls().to_numpy().astype(float)
    bordas = np.quantile(e, np.linspace(0, 1, bins + 1))
    bordas[0], bordas[-1] = -np.inf, np.inf
    e_p = np.clip(np.histogram(e, bordas)[0] / len(e), 1e-6, None)
    a_p = np.clip(np.histogram(a, bordas)[0] / len(a), 1e-6, None)
    contrib = (a_p - e_p) * np.log(a_p / e_p)
    return {"psi": float(contrib.sum()),
            "by_bin": pl.DataFrame({"bin": np.arange(1, bins + 1), "expected": e_p, "actual": a_p, "contribution": contrib})}


def calibration_table(df, by: str, pd_col: str = "pd", target: str = "target") -> pl.DataFrame:
    """PD esperada (média do modelo) contra a taxa de maus observada, por faixa.

    O que mede
        Se o nível da PD está certo em cada faixa.

    Como ler
        `actual / expected` ≈ 1 é calibrado; < 1 o modelo superestima o risco; > 1 subestima.
        Se o `expected` cai fora de `actual ± ci_half_width`, a diferença não é ruído.

    Como é construída
        `avg(pd)`, `avg(target)`, a razão e o IC normal do observado (±1,96·√(p(1−p)/n)).

    Armadilhas
        Calibrar numa safra que não representa o presente esconde erro de nível (o OOT_A, de
        jan–mar/2020, tem a taxa de maus mais alta da base).

    Pergunta de comitê
        "O modelo está calibrado?" Mostre esta tabela e o `psi`; AUC sozinho não responde.
    """
    d = _pl(df)
    return (d.group_by(by)
            .agg(pl.len().alias("casos"), pl.col(pd_col).mean().alias("expected"), pl.col(target).mean().alias("actual"))
            .with_columns((pl.col("actual") / pl.col("expected")).alias("actual_over_expected"),
                          (1.96 * (pl.col("actual") * (1 - pl.col("actual")) / pl.col("casos")).sqrt()).alias("ci_half_width"))
            .sort(by))


def bootstrap_ci(df, score_col: str = "pd", target: str = "target", n: int = 200, seed: int = 0, alpha: float = 0.05) -> dict:
    """Intervalo de confiança por bootstrap (percentil) para AUC, Gini e KS.

    Como ler
        Dois modelos (ou duas safras) com ICs sobrepostos não têm diferença de Gini demonstrada.

    Armadilhas
        Reamostra casos, não semanas: não captura a variação entre safras.
    """
    d = _pl(df).select(score_col, target).drop_nulls()
    s, y = d[score_col].to_numpy().astype(float), d[target].to_numpy().astype(int)
    rng = np.random.default_rng(seed)
    res = {"auc": [], "gini": [], "ks": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        m = discrimination(pl.DataFrame({"s": s[i], "y": y[i]}), "s", "y")
        for k in res:
            res[k].append(m[k])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {f"{k}_{lado}": float(v) for k, vals in res.items() for lado, v in zip(("inf", "sup"), np.percentile(vals, q))}


def bootstrap_diferenca(df, col_a: str, col_b: str, target: str = "target", n: int = 200, seed: int = 0,
                        alpha: float = 0.05) -> dict:
    """Diferença de Gini (b − a) com IC por bootstrap **pareado**: cada reamostra avalia os dois modelos nos
    mesmos casos.

    Como ler
        IC que não contém 0 = diferença demonstrada entre os modelos naquela população.

    Armadilhas
        Comparar dois ICs individuais sobrepostos não basta (é conservador); use a diferença pareada.
    """
    d = _pl(df).select(col_a, col_b, target).drop_nulls()
    a, b = d[col_a].to_numpy().astype(float), d[col_b].to_numpy().astype(float)
    y = d[target].to_numpy().astype(int)
    rng = np.random.default_rng(seed)
    difs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        ga = discrimination(pl.DataFrame({"s": a[i], "y": y[i]}), "s", "y")["gini"]
        gb = discrimination(pl.DataFrame({"s": b[i], "y": y[i]}), "s", "y")["gini"]
        difs.append(gb - ga)
    ponto = discrimination(pl.DataFrame({"s": b, "y": y}), "s", "y")["gini"] - discrimination(pl.DataFrame({"s": a, "y": y}), "s", "y")["gini"]
    inf, sup = np.percentile(difs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"dif_gini": float(ponto), "dif_inf": float(inf), "dif_sup": float(sup), "significativa": bool(inf > 0 or sup < 0)}


def calibration_slope_intercept(df, pd_col: str = "pd", target: str = "target") -> dict:
    """Regressão logística do target sobre logit(PD): slope ≈ 1 e intercept ≈ 0 é calibrado.

    Como ler
        Slope < 1: PDs extremas demais (sobreajuste); slope > 1: PDs comprimidas. Intercept > 0: o
        modelo subestima o risco na população avaliada.
    """
    import statsmodels.api as sm
    d = _pl(df).select(pd_col, target).drop_nulls()
    p = np.clip(d[pd_col].to_numpy().astype(float), 1e-9, 1 - 1e-9)
    x = np.log(p / (1 - p))
    y = d[target].to_numpy().astype(int)
    ajuste = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
    # intercepto "in the large": só o deslocamento, com slope fixo em 1
    deslocamento = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=x).fit()
    return {"slope": float(ajuste.params[1]), "intercept": float(ajuste.params[0]),
            "intercept_in_the_large": float(deslocamento.params[0])}


def hosmer_lemeshow(df, pd_col: str = "pd", target: str = "target", grupos: int = 10) -> dict:
    """Teste de Hosmer-Lemeshow por decis de PD.

    Armadilhas
        Com centenas de milhares de casos, qualquer desvio pequeno rejeita (p ≈ 0). Leia junto com
        `calibration_table`, que mostra o tamanho do desvio.
    """
    d = _pl(df).select(pd_col, target).drop_nulls()
    p, y = d[pd_col].to_numpy().astype(float), d[target].to_numpy().astype(int)
    cortes = np.quantile(p, np.linspace(0, 1, grupos + 1))
    g = np.clip(np.searchsorted(cortes[1:-1], p, side="right"), 0, grupos - 1)
    hl = 0.0
    for k in range(grupos):
        m = g == k
        n, obs, esp = m.sum(), y[m].sum(), p[m].sum()
        if n and 0 < esp < n:
            hl += (obs - esp) ** 2 / (esp * (1 - esp / n))
    return {"hl": float(hl), "gl": grupos - 2, "p_valor": float(1 - stats.chi2.cdf(hl, grupos - 2))}


def estabilidade_competicao(gini_por_semana: pl.DataFrame, semana: str = "WEEK_NUM", gini: str = "gini") -> dict:
    """Métrica de estabilidade da competição Home Credit.

    O que mede
        Média do Gini semanal, penalizada por tendência de queda e por oscilação:
        `média(gini) + 88·min(0, a) − 0,5·dp(resíduos)`, com `a` a inclinação da reta gini ~ semana.

    Como ler
        Quanto maior, melhor. Um modelo com Gini alto mas caindo semana a semana perde pontos.
    """
    d = _pl(gini_por_semana).sort(semana)
    x, g = d[semana].to_numpy().astype(float), d[gini].to_numpy().astype(float)
    a, b = np.polyfit(x, g, 1)
    residuos = g - (a * x + b)
    return {"media_gini": float(g.mean()), "inclinacao": float(a), "dp_residuos": float(residuos.std()),
            "metrica": float(g.mean() + 88.0 * min(0.0, a) - 0.5 * residuos.std()), "semanas": int(len(g))}


def score_pontos(pd_, pdo: float = 20.0, base: float = 600.0, odds_base: float = 50.0) -> np.ndarray:
    """Escala de pontos: 600 pontos para odds bons:maus de 50:1, +20 pontos dobram as odds (PDO).

    Score maior = menor risco.
    """
    p = np.clip(np.asarray(pd_, dtype=float), 1e-9, 1 - 1e-9)
    fator = pdo / math.log(2)
    return base + fator * (np.log((1 - p) / p) - math.log(odds_base))
