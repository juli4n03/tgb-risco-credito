"""
Consultas SQL no Databricks pelo CLI (API de SQL Statements), sem dependências além da stdlib.

Usado pelos geradores de documentação para baixar as tabelas pequenas de `tcc_relatorios`.
O CLI é procurado em: variável DATABRICKS_CLI, PATH, ou a cópia que vem com a extensão do VS Code.
"""

import glob
import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import Dict, List

PERFIL = os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
WAREHOUSE_ID = os.environ.get("TCC_WAREHOUSE_ID", "78e5431c50fdec98")  # Serverless Starter Warehouse


def _cli() -> str:
    candidatos = [os.environ.get("DATABRICKS_CLI"), shutil.which("databricks")]
    candidatos += sorted(glob.glob(os.path.expanduser(
        "~/.vscode/extensions/databricks.databricks-*/bin/databricks*")), reverse=True)
    for c in candidatos:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError("CLI do Databricks não encontrado (defina DATABRICKS_CLI)")


def _api(metodo: str, caminho: str, corpo: dict = None) -> dict:
    cmd = [_cli(), "-p", PERFIL, "api", metodo, caminho]
    arquivo = None
    if corpo is not None:
        arquivo = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(corpo, arquivo)
        arquivo.close()
        cmd += ["--json", "@" + arquivo.name]
    try:
        saida = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    finally:
        if arquivo:
            os.unlink(arquivo.name)
    return json.loads(saida)


def consultar(sql: str) -> List[Dict]:
    """Executa `sql` no SQL warehouse e devolve as linhas como dicionários (valores já tipados)."""
    r = _api("post", "/api/2.0/sql/statements", {
        "warehouse_id": WAREHOUSE_ID, "statement": sql,
        "wait_timeout": "50s", "on_wait_timeout": "CONTINUE",
        "disposition": "INLINE", "format": "JSON_ARRAY",
    })
    sid = r["statement_id"]
    while r["status"]["state"] in ("PENDING", "RUNNING"):
        time.sleep(2)
        r = _api("get", f"/api/2.0/sql/statements/{sid}")
    if r["status"]["state"] != "SUCCEEDED":
        raise RuntimeError(f"SQL falhou: {r['status']}\n{sql}")

    colunas = r["manifest"]["schema"]["columns"]
    linhas = list(r.get("result", {}).get("data_array") or [])
    proximo = r.get("result", {}).get("next_chunk_index")
    while proximo is not None:
        bloco = _api("get", f"/api/2.0/sql/statements/{sid}/result/chunks/{proximo}")
        linhas += bloco.get("data_array") or []
        proximo = bloco.get("next_chunk_index")

    return [{c["name"]: _converter(v, c["type_name"]) for c, v in zip(colunas, linha)} for linha in linhas]


def _converter(valor, tipo: str):
    if valor is None:
        return None
    if tipo in ("LONG", "INT", "SHORT", "BYTE"):
        return int(valor)
    if tipo in ("DOUBLE", "FLOAT", "DECIMAL"):
        return float(valor)
    if tipo == "BOOLEAN":
        return valor == "true"
    return valor
