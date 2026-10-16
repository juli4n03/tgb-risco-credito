"""
Baixa do Databricks tudo o que a documentação da Fase 1 usa e grava em
`documentacao/fase_1/dados_fase1.json`. O gerador (`gerar_fase1.py`) só lê esse JSON,
então o relatório pode ser regerado sem acesso ao workspace.

    py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase1.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dbsql import _api, consultar  # noqa: E402

R = "workspace.tcc_relatorios"
S = "workspace.tcc_silver"
SAIDA = Path(__file__).resolve().parents[1] / "fase_1" / "dados_fase1.json"


def execucao_job(trecho_nome: str, task_obrigatoria: str) -> dict:
    """Última execução bem-sucedida do Job que contém `task_obrigatoria`, com a duração de cada task."""
    jobs = _api("get", "/api/2.2/jobs/list?limit=100").get("jobs", [])
    job = next(j for j in jobs if trecho_nome in j["settings"]["name"])
    runs = _api("get", f"/api/2.2/jobs/runs/list?job_id={job['job_id']}&limit=25&completed_only=true").get("runs", [])
    for resumo in runs:
        run = _api("get", f"/api/2.2/jobs/runs/get?run_id={resumo['run_id']}")
        # com repair run, cada task aparece uma vez por tentativa: fica a última
        tasks = {}
        for t in sorted(run.get("tasks", []), key=lambda t: t.get("attempt_number", 0)):
            tasks[t["task_key"]] = t
        # A task precisa ter rodado de fato: execuções com --only marcam as demais como DISABLED.
        if tasks.get(task_obrigatoria, {}).get("state", {}).get("result_state") == "SUCCESS":
            return {
                "job_id": job["job_id"], "job_nome": job["settings"]["name"], "run_id": run["run_id"],
                "url": run.get("run_page_url"),
                "inicio": datetime.fromtimestamp(run["start_time"] / 1000, timezone.utc).isoformat(),
                "duracao_min": round((run["end_time"] - run["start_time"]) / 60000, 1),
                "duracao_tarefas_min": round(sum(t["end_time"] - t["start_time"] for t in tasks.values()
                                                 if t["state"].get("result_state") == "SUCCESS") / 60000, 1),
                "repairs": sum(1 for t in run.get("tasks", []) if t.get("attempt_number", 0) > 0),
                "tasks": [
                    {"task": k, "estado": t["state"].get("result_state"), "tentativa": t.get("attempt_number", 0),
                     "duracao_min": round((t["end_time"] - t["start_time"]) / 60000, 1)}
                    for k, t in tasks.items()
                ],
            }
    raise RuntimeError("nenhuma execução bem-sucedida encontrada")


def main():
    dados = {
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "execucao_ingestao": execucao_job("tcc_v2_fase1", "ingestao"),
        "execucao_perfil": execucao_job("tcc_v2_fase1", "perfil_bronze"),
        "inventario": consultar(f"SELECT * EXCEPT (validado_em) FROM {R}.inventario_bronze ORDER BY linhas_bronze DESC"),
        "fontes": consultar(f"SELECT * EXCEPT (gerado_em) FROM {R}.perfil_fontes ORDER BY linhas DESC"),
        "colunas": consultar(f"SELECT * EXCEPT (gerado_em) FROM {R}.perfil_colunas ORDER BY fonte, ordem"),
        "categorias": consultar(f"SELECT * EXCEPT (gerado_em) FROM {R}.perfil_categorias ORDER BY fonte, coluna, rank"),
        "datas_decisao": consultar(f"SELECT * EXCEPT (gerado_em) FROM {R}.perfil_datas_decisao ORDER BY fonte, coluna"),
        "cobertura": consultar(f"SELECT * EXCEPT (gerado_em) FROM {R}.cobertura_fonte_safra ORDER BY fonte, MONTH"),
        "volumetria": consultar(f"SELECT * FROM {R}.volumetria_particao ORDER BY MONTH, particao"),
        "semanas": consultar(
            f"SELECT WEEK_NUM, particao, COUNT(*) AS casos, SUM(target) AS maus FROM {S}.spine "
            "GROUP BY WEEK_NUM, particao ORDER BY WEEK_NUM"
        ),
        "spine_colunas": consultar(
            "SELECT column_name, data_type, comment FROM workspace.information_schema.columns "
            "WHERE table_schema = 'tcc_silver' AND table_name = 'spine' ORDER BY ordinal_position"
        ),
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"gravado {SAIDA} ({SAIDA.stat().st_size / 1024:.0f} KB)")
    for k, v in dados.items():
        if isinstance(v, list):
            print(f"  {k}: {len(v)} linhas")


if __name__ == "__main__":
    main()
