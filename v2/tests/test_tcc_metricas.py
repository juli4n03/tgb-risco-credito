"""
Testes de tcc_metricas contra referências independentes (sklearn e fórmulas diretas).

    py -3.12 tests/test_tcc_metricas.py
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Projeto_V2" / "pipeline"))
import tcc_metricas as tm  # noqa: E402

rng = np.random.default_rng(7)
N = 20_000
y = rng.binomial(1, 0.05, N)
pd_ = 1 / (1 + np.exp(-(-3 + 1.2 * y + rng.normal(0, 1, N))))
pd_[:500] = np.round(pd_[:500], 2)          # empates
DF = pl.DataFrame({"pd": pd_, "target": y})


def test_auc_gini_ks_batem_com_sklearn():
    m = tm.discrimination(DF)
    assert abs(m["auc"] - roc_auc_score(y, pd_)) < 1e-12
    assert abs(m["gini"] - (2 * m["auc"] - 1)) < 1e-12
    fpr, tpr, _ = roc_curve(y, pd_)
    assert abs(m["ks"] - np.max(tpr - fpr)) < 1e-12  # roc_curve também avalia só nas fronteiras entre valores
    assert m["n"] == N and abs(m["bad_rate"] - y.mean()) < 1e-12


def test_ks_com_empates_nao_depende_da_ordem():
    # score em degraus (como o scorecard): a ordem das linhas dentro dos empates não pode mudar o KS
    s = np.repeat([0.1, 0.2, 0.3], 1000)
    yy = rng.binomial(1, 0.3, 3000)
    a = tm.discrimination(pl.DataFrame({"pd": s, "target": yy}))
    i = rng.permutation(3000)
    b = tm.discrimination(pl.DataFrame({"pd": s[i], "target": yy[i]}))
    assert abs(a["ks"] - b["ks"]) < 1e-12 and abs(a["auc"] - b["auc"]) < 1e-12


def test_score_invertido_da_auc_complementar():
    inv = tm.discrimination(DF.with_columns(-pl.col("pd")))
    assert abs(inv["auc"] - (1 - tm.discrimination(DF)["auc"])) < 1e-12


def test_bootstrap_diferenca_pareada():
    melhor = pd_ + 0.5 * y * rng.uniform(0, 1, N)          # modelo b separa mais
    d = DF.with_columns(pl.Series("pd_b", melhor))
    r = tm.bootstrap_diferenca(d, "pd", "pd_b", n=50, seed=1)
    ponto = tm.discrimination(d, "pd_b")["gini"] - tm.discrimination(d, "pd")["gini"]
    assert abs(r["dif_gini"] - ponto) < 1e-12 and r["dif_inf"] <= r["dif_gini"] <= r["dif_sup"]
    assert r["significativa"] and r["dif_inf"] > 0
    igual = tm.bootstrap_diferenca(DF.with_columns(pl.col("pd").alias("pd_b")), "pd", "pd_b", n=20, seed=1)
    assert igual["dif_gini"] == 0 and not igual["significativa"]


def test_psi():
    assert tm.psi(DF, DF)["psi"] < 1e-12
    deslocado = DF.with_columns(pl.col("pd") * 1.5)
    r = tm.psi(DF, deslocado)
    assert r["psi"] > 0.1 and r["by_bin"].height == 10
    assert abs(r["by_bin"]["expected"].sum() - 1) < 1e-4


def test_calibracao_e_hl():
    faixas = DF.with_columns((pl.col("pd").rank("ordinal") * 10 // (N + 1)).alias("faixa"))
    t = tm.calibration_table(faixas, by="faixa")
    assert t.height == 10 and (t["casos"].sum() == N)
    hl = tm.hosmer_lemeshow(DF)
    assert hl["gl"] == 8 and 0 <= hl["p_valor"] <= 1


def test_estabilidade_e_score():
    sem = pl.DataFrame({"WEEK_NUM": list(range(10)), "gini": [0.5 - 0.01 * i for i in range(10)]})
    e = tm.estabilidade_competicao(sem)
    assert abs(e["inclinacao"] + 0.01) < 1e-9 and abs(e["metrica"] - (e["media_gini"] - 0.88)) < 1e-6
    s = tm.score_pontos([1 / 51, 1 / 101])     # odds 50:1 e 100:1
    assert abs(s[0] - 600) < 1e-6 and abs(s[1] - 600 - 20 * np.log2(100 / 50)) < 1e-6


if __name__ == "__main__":
    testes = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in testes:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(testes)} testes passaram")
