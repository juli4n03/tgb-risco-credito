"""
Extração do Databricks para Polars — a função `extrai()` que o template da skill `estilo-analise` pede na célula 4.

O SQL só faz SELECT + filtro (regra da skill); a lógica fica em Polars. O resultado vem da API de SQL Statements
como Arrow (links externos pré-assinados), sem pandas no caminho. O CLI do Databricks é procurado em DATABRICKS_CLI,
no PATH ou na cópia que vem com a extensão do VS Code.

    from v3.lib.extracao import extrai
    df_spine = extrai("SELECT case_id, particao, target FROM workspace.tcc_silver.spine WHERE particao = 'DES'")
"""

from __future__ import annotations

import glob
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.ipc as ipc

PERFIL = os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
WAREHOUSE_ID = os.environ.get("TCC_WAREHOUSE_ID", "78e5431c50fdec98")   # Serverless Starter Warehouse
COTA_ESGOTADA = ("currently disabled temporarily", "Cannot create the resource", "could not be processed by the warehouse")


class ComputeIndisponivel(RuntimeError):
    """O Free Edition recusou compute (cota): esperar a liberação, não é erro de código."""


def _cli() -> str:
    candidatos = [os.environ.get("DATABRICKS_CLI"), shutil.which("databricks")]
    candidatos += sorted(glob.glob(os.path.expanduser("~/.vscode/extensions/databricks.databricks-*/bin/databricks*")), reverse=True)
    for c in candidatos:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError("CLI do Databricks não encontrado (defina DATABRICKS_CLI)")


def _api(metodo: str, caminho: str, corpo: dict | None = None) -> dict:
    cmd = [_cli(), "-p", PERFIL, "api", metodo, caminho]
    arquivo = None
    if corpo is not None:
        arquivo = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(corpo, arquivo)
        arquivo.close()
        cmd += ["--json", "@" + arquivo.name]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    finally:
        if arquivo:
            os.unlink(arquivo.name)
    if p.returncode != 0:
        erro = (p.stderr or p.stdout).strip()
        if any(m in erro for m in COTA_ESGOTADA):
            raise ComputeIndisponivel(erro)
        raise RuntimeError(f"databricks api {metodo} {caminho}: {erro}")
    return json.loads(p.stdout)


def _executar(sql: str, disposicao: str, formato: str) -> tuple[str, dict]:
    r = _api("post", "/api/2.0/sql/statements", {
        "warehouse_id": WAREHOUSE_ID, "statement": sql, "wait_timeout": "50s", "on_wait_timeout": "CONTINUE",
        "disposition": disposicao, "format": formato,
    })
    sid = r["statement_id"]
    while r["status"]["state"] in ("PENDING", "RUNNING"):
        time.sleep(3)
        r = _api("get", f"/api/2.0/sql/statements/{sid}")
    if r["status"]["state"] != "SUCCEEDED":
        raise RuntimeError(f"SQL falhou: {r['status']}\n{sql[:500]}")
    return sid, r


def extrai(sql: str, cache: str | Path | None = None) -> pl.DataFrame:
    """Executa `sql` no SQL warehouse e devolve um DataFrame Polars (via Arrow).

    Com `cache`, grava o resultado em parquet e reaproveita o arquivo nas próximas chamadas: as extrações grandes
    rodam uma vez e o notebook continua reproduzível offline (o arquivo fica em v3/dados/, fora do git).
    """
    if cache is not None and Path(cache).exists():
        return pl.read_parquet(cache)
    sid, r = _executar(sql, "EXTERNAL_LINKS", "ARROW_STREAM")
    tabelas, links = [], list(r["result"].get("external_links") or [])
    while links:
        link = links.pop(0)
        with urllib.request.urlopen(link["external_link"]) as resp:      # link pré-assinado: sem token
            tabelas.append(ipc.open_stream(io.BytesIO(resp.read())).read_all())
        if link.get("next_chunk_index") is not None:
            links += _api("get", f"/api/2.0/sql/statements/{sid}/result/chunks/{link['next_chunk_index']}").get("external_links") or []
    if tabelas:
        df = pl.from_arrow(pa.concat_tables(tabelas))
    else:   # resultado vazio: monta o schema a partir do manifesto
        df = pl.DataFrame({c["name"]: [] for c in r["manifest"]["schema"]["columns"]})
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(cache)
    return df


def consultar(sql: str) -> list[dict]:
    """Consulta pequena (metadados, contagens): linhas como dicionários, valores já tipados."""
    sid, r = _executar(sql, "INLINE", "JSON_ARRAY")
    colunas = r["manifest"]["schema"]["columns"]
    linhas = list(r.get("result", {}).get("data_array") or [])
    proximo = r.get("result", {}).get("next_chunk_index")
    while proximo is not None:
        bloco = _api("get", f"/api/2.0/sql/statements/{sid}/result/chunks/{proximo}")
        linhas += bloco.get("data_array") or []
        proximo = bloco.get("next_chunk_index")
    conv = {"LONG": int, "INT": int, "SHORT": int, "BYTE": int, "DOUBLE": float, "FLOAT": float, "DECIMAL": float,
            "BOOLEAN": lambda v: v == "true"}
    return [{c["name"]: (None if v is None else conv.get(c["type_name"], str)(v)) for c, v in zip(colunas, linha)}
            for linha in linhas]
