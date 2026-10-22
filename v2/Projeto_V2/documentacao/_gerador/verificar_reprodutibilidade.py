"""
Roda o Job da Fase 3 duas vezes seguidas e compara as saídas (métricas, coeficientes, funil).
Grava `fase_4/reprodutibilidade.json`. O bundle precisa estar publicado (`databricks bundle deploy`).

    py -3.12 Projeto_V2/documentacao/_gerador/verificar_reprodutibilidade.py
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from dbsql import _api, consultar  # noqa: E402

SAIDA = AQUI.parent / "fase_4" / "reprodutibilidade.json"


def rodar(job_id):
    run_id = _api("post", "/api/2.2/jobs/run-now", {"job_id": job_id})["run_id"]
    while True:
        time.sleep(60)
        r = _api("get", f"/api/2.2/jobs/runs/get?run_id={run_id}")
        if r["state"]["life_cycle_state"] in ("TERMINATED", "INTERNAL_ERROR", "SKIPPED"):
            return run_id, r["state"].get("result_state"), round((r["end_time"] - r["start_time"]) / 60000, 1)


def foto():
    return {
        "metricas": consultar("SELECT modelo, recorte, auc, gini, ks FROM workspace.tcc_relatorios.metricas_particao ORDER BY 1, 2"),
        "coeficientes": consultar("SELECT feature, coef FROM workspace.tcc_ml.coeficientes ORDER BY feature"),
        "funil": consultar("SELECT coalesce(etapa_saida, 'aprovada') AS etapa, COUNT(*) AS n FROM workspace.tcc_ml.funil_selecao GROUP BY 1 ORDER BY 1"),
        "modelos": consultar("SELECT modelo, versao FROM workspace.tcc_ml.modelos_registrados ORDER BY 1"),
    }


def main():
    jobs = _api("get", "/api/2.2/jobs/list?limit=100").get("jobs", [])
    job_id = next(j["job_id"] for j in jobs if "tcc_v2_fase3" in j["settings"]["name"])
    rodadas = []
    for i in (1, 2):
        run_id, estado, dur = rodar(job_id)
        print(f"rodada {i}: run {run_id} {estado} {dur} min", flush=True)
        if estado != "SUCCESS":
            raise SystemExit(f"rodada {i} falhou")
        rodadas.append({"run_id": run_id, "duracao_min": dur, **foto()})
    a, b = rodadas
    dif_gini = max(abs(x["gini"] - y["gini"]) for x, y in zip(a["metricas"], b["metricas"]))
    mesmas_vars = [c["feature"] for c in a["coeficientes"]] == [c["feature"] for c in b["coeficientes"]]
    dif_coef = max((abs(x["coef"] - y["coef"]) for x, y in zip(a["coeficientes"], b["coeficientes"])), default=None) if mesmas_vars else None
    resultado = {"gerado_em": datetime.now(timezone.utc).isoformat(), "rodadas": rodadas,
                 "max_dif_gini": dif_gini, "mesmas_variaveis": mesmas_vars, "max_dif_coef": dif_coef,
                 "mesmo_funil": a["funil"] == b["funil"]}
    SAIDA.write_text(json.dumps(resultado, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in resultado.items() if k != "rodadas"}, indent=1))


if __name__ == "__main__":
    main()
