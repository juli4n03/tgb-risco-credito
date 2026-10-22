"""
Baixa a base de modelagem da V2 inteira (todas as partições, todas as features) com as PDs dos modelos da V2,
em blocos parquet, para a triagem e a modelagem locais da V3.

Retomável: os blocos saem em ordem de case_id; se o Databricks descartar o resultado no meio do download (acontece em
extrações longas), a próxima rodada consulta só `case_id > último gravado` e continua a numeração. No fim confere
casos, maus e unicidade do case_id contra a spine da V2 e grava `_SUCCESS`.

    ~/.claude-local/venvs/data-science/Scripts/python v3/lib/exportar_base.py
"""

import json
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.lib.extracao import consultar, grava_statement  # noqa: E402
from v3.lib.kit import DIR_DADOS  # noqa: E402

DESTINO = DIR_DADOS / "base_v2_completa"
CASOS, MAUS = 1_526_659, 47_994
RODADAS = 10


def main():
    if (DESTINO / "_SUCCESS").exists():
        print("já exportada:", (DESTINO / "_SUCCESS").read_text()); return
    DESTINO.mkdir(parents=True, exist_ok=True)
    scores = [r["col_name"] for r in consultar("SHOW COLUMNS IN workspace.tcc_gold.dados_com_score")
              if r["col_name"].startswith(("pd_", "score_", "faixa_"))]
    base = ("SELECT b.*, " + ", ".join(f"s.{c}" for c in scores)
            + " FROM workspace.tcc_gold.base_features b JOIN workspace.tcc_gold.dados_com_score s USING (case_id)")
    t0 = time.time()
    for rodada in range(RODADAS):
        partes = sorted(DESTINO.glob("parte_*.parquet"))
        ultimo = pl.scan_parquet(partes[-1]).select(pl.col("case_id").max()).collect().item() if partes else None
        filtro = f" WHERE b.case_id > {ultimo}" if ultimo is not None else ""
        print(f"rodada {rodada}: {len(partes)} blocos gravados, a partir de case_id > {ultimo}", flush=True)
        try:
            grava_statement(base + filtro + " ORDER BY b.case_id", DESTINO, inicio=len(partes))
            break
        except RuntimeError as erro:                     # resultado descartado pelo Databricks: retoma do último bloco
            print(f"rodada {rodada} interrompida: {str(erro)[:160]}", flush=True)
    else:
        raise RuntimeError(f"exportação não terminou em {RODADAS} rodadas")
    lf = pl.scan_parquet(DESTINO / "parte_*.parquet")
    n, maus, unicos = lf.select(pl.len(), pl.col("target").sum(), pl.col("case_id").n_unique()).collect().row(0)
    assert (n, maus, unicos) == (CASOS, MAUS, CASOS), f"exportação inconsistente: {n} linhas, {maus} maus, {unicos} case_id"
    info = {"linhas": n, "maus": maus, "blocos": len(list(DESTINO.glob("parte_*.parquet"))), "minutos": round((time.time() - t0) / 60, 1)}
    (DESTINO / "_SUCCESS").write_text(json.dumps(info), encoding="utf-8")
    print("OK", info)


if __name__ == "__main__":
    main()
