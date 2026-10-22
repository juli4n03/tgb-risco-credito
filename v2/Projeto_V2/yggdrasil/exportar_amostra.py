"""
Exporta do Databricks a amostra usada na verificação cruzada com o Yggdrasil (skill data-science).

Amostra determinística por hash do case_id: 15% de DES, 30% de OOS e 30% do OOT, com as variáveis
aprovadas até a etapa 5 do funil (valores originais), o target, a safra e as PDs dos modelos da Fase 3.
Baixa o resultado como Arrow (API de SQL Statements com links externos) e grava em
`Projeto_V2/yggdrasil/dados/amostra.parquet` (fora do git).

    ~/.claude-local/venvs/data-science/Scripts/python Projeto_V2/yggdrasil/exportar_amostra.py
"""

import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "documentacao" / "_gerador"))
from dbsql import WAREHOUSE_ID, _api, consultar  # noqa: E402

FRACAO = {"DES": 150, "OOS": 300, "OOT": 300}       # milésimos por partição
SEMENTE = 20261016
SAIDA = AQUI / "dados" / "amostra.parquet"


def main():
    feats = [r["feature"] for r in consultar(
        "SELECT feature FROM workspace.tcc_ml.funil_selecao "
        "WHERE etapa_saida IS NULL OR etapa_saida IN ('6_correlacao', '6_top60', '7_logistica', 'no_scorecard') ORDER BY iv DESC")]
    pds = [r["col_name"] for r in consultar("SHOW COLUMNS IN workspace.tcc_gold.dados_com_score") if r["col_name"].startswith("pd_")]
    filtro = " OR ".join(f"(b.particao = '{p}' AND pmod(xxhash64(b.case_id, {SEMENTE}), 1000) < {m})" for p, m in FRACAO.items())
    sql = (f"SELECT b.case_id, b.date_decision, b.MONTH, b.WEEK_NUM, b.target, b.periodo, b.particao, "
           + ", ".join(f"b.`{f}`" for f in feats) + ", " + ", ".join(f"s.{p}" for p in pds)
           + " FROM workspace.tcc_gold.base_features b JOIN workspace.tcc_gold.dados_com_score s USING (case_id) "
           + f"WHERE {filtro} ORDER BY b.case_id")
    r = _api("post", "/api/2.0/sql/statements", {"warehouse_id": WAREHOUSE_ID, "statement": sql, "wait_timeout": "50s",
                                                  "on_wait_timeout": "CONTINUE", "disposition": "EXTERNAL_LINKS",
                                                  "format": "ARROW_STREAM"})
    sid = r["statement_id"]
    while r["status"]["state"] in ("PENDING", "RUNNING"):
        time.sleep(3)
        r = _api("get", f"/api/2.0/sql/statements/{sid}")
    if r["status"]["state"] != "SUCCEEDED":
        raise RuntimeError(r["status"])

    tabelas, links = [], list(r["result"].get("external_links") or [])
    while links:
        link = links.pop(0)
        with urllib.request.urlopen(link["external_link"]) as resp:   # link pré-assinado: sem token
            tabelas.append(ipc.open_stream(io.BytesIO(resp.read())).read_all())
        if link.get("next_chunk_index") is not None:
            links += _api("get", f"/api/2.0/sql/statements/{sid}/result/chunks/{link['next_chunk_index']}").get("external_links") or []
    tabela = pa.concat_tables(tabelas)
    SAIDA.parent.mkdir(exist_ok=True)
    pq.write_table(tabela, SAIDA)
    (AQUI / "dados" / "variaveis.json").write_text(json.dumps({"features": feats, "pds": pds}, indent=1), encoding="utf-8")
    print(f"{tabela.num_rows:,} linhas x {tabela.num_columns} colunas -> {SAIDA} ({SAIDA.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
