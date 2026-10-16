"""
Baixa do Databricks tudo o que a documentação da Fase 2 usa e grava em
`documentacao/fase_2/dados_fase2.json`.

    py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase2.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parents[1] / "pipeline"))
import tcc_config as cfg  # noqa: E402
from dbsql import _api, consultar  # noqa: E402
from exportar_fase1 import execucao_job  # noqa: E402

R, S, G, M, B = (f"workspace.tcc_{c}" for c in ("relatorios", "silver", "gold", "ml", "bronze"))
SAIDA = AQUI.parent / "fase_2" / "dados_fase2.json"


def sql_corte(nome: str, conj: dict) -> str:
    """Registros da origem, sem âncora e com âncora na data da decisão ou depois (descartados)."""
    if conj["tipo"] == "fiscal":
        partes = [f"SELECT case_id, {p['data'] or 'CAST(NULL AS DATE)'} AS a FROM {B}.{p['fonte']}" for p in conj["partes"]]
        origem = " UNION ALL ".join(partes)
    elif "ancora" in conj:
        origem = f"SELECT case_id, {conj['ancora']} AS a FROM {B}.{conj['fonte']}"
    elif "ancora_expr" in conj:
        origem = f"SELECT case_id, {conj['ancora_expr']} AS a FROM {B}.{conj['fonte']}"
    elif "ancora_pai" in conj:
        pai = conj["ancora_pai"]
        origem = (f"SELECT f.case_id, p.a FROM {B}.{conj['fonte']} f LEFT JOIN "
                  f"(SELECT case_id, num_group1, MAX({pai['coluna']}) a FROM {B}.{pai['fonte']} GROUP BY 1, 2) p "
                  f"USING (case_id, num_group1)")
    else:
        origem = f"SELECT case_id, CAST(NULL AS DATE) AS a FROM {B}.{conj['fonte']}"
    depois = "add_months(o.a, 1) > s.date_decision" if conj.get("ancora_fim_mes") else "o.a >= s.date_decision"
    return (f"SELECT '{nome}' AS conjunto, COUNT(*) AS registros, "
            f"SUM(CASE WHEN o.a IS NULL THEN 1 ELSE 0 END) AS sem_ancora, "
            f"SUM(CASE WHEN o.a IS NOT NULL AND {depois} THEN 1 ELSE 0 END) AS descartados "
            f"FROM ({origem}) o JOIN {S}.spine s USING (case_id)")


def eventos_pipeline(trecho_nome: str) -> dict:
    """Linhas gravadas e expectations por dataset na última atualização do pipeline."""
    pipes = _api("get", "/api/2.0/pipelines?max_results=100").get("statuses", [])
    p = next(x for x in pipes if trecho_nome in x["name"])
    eventos = _api("get", f"/api/2.0/pipelines/{p['pipeline_id']}/events?max_results=250&order_by=timestamp%20desc").get("events", [])
    ultima = next((e["origin"]["update_id"] for e in eventos if e.get("event_type") == "update_progress"
                   and e["details"]["update_progress"]["state"] == "COMPLETED"), None)
    fluxos, inicio, fim = {}, None, None
    for e in eventos:
        if e["origin"].get("update_id") != ultima:
            continue
        if e.get("event_type") == "update_progress":
            estado = e["details"]["update_progress"]["state"]
            if estado == "COMPLETED":
                fim = e["timestamp"]
            if estado in ("INITIALIZING", "CREATED", "WAITING_FOR_RESOURCES"):
                inicio = min(inicio or e["timestamp"], e["timestamp"])
        if e.get("event_type") == "flow_progress":
            fp = e["details"]["flow_progress"]
            nome = e["origin"].get("flow_name") or e["origin"].get("dataset_name")
            item = fluxos.setdefault(nome, {"dataset": nome})
            if fp.get("status") == "COMPLETED":
                item["linhas"] = (fp.get("metrics") or {}).get("num_output_rows")
                item["expectations"] = (fp.get("data_quality") or {}).get("expectations")
    return {"pipeline_id": p["pipeline_id"], "nome": p["name"], "update_id": ultima,
            "inicio": inicio, "fim": fim, "fluxos": list(fluxos.values())}


def main():
    flags = [f"tem__{n}" for n in cfg.CONJUNTOS_FEATURES]
    cobertura_sql = (f"SELECT MONTH, COUNT(*) AS casos, " + ", ".join(f"AVG({f}) AS {f}" for f in flags) +
                     f" FROM {G}.base_features GROUP BY MONTH ORDER BY MONTH")
    dados = {
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "execucao": execucao_job("tcc_v2_fase2", "features"),
        "pipeline": eventos_pipeline("tcc_v2_fase2_features"),
        "conjuntos": [{"nome": n, **{k: v for k, v in c.items() if k != "partes"},
                       "fontes": cfg.fontes_do_conjunto(n)} for n, c in cfg.CONJUNTOS_FEATURES.items()],
        "regras": {"metadado": cfg.COLUNAS_METADADO, "planejadas": cfg.DATAS_PLANEJADAS,
                   "janelas": list(cfg.JANELAS_MESES), "limite_alta_card": cfg.LIMITE_ALTA_CARDINALIDADE,
                   "top_categorias": cfg.TOP_CATEGORIAS, "desconhecido": cfg.DESCONHECIDO,
                   "datas_validas": [cfg.DATA_MIN_VALIDA, cfg.DATA_MAX_VALIDA]},
        "contrato": consultar(f"SELECT * EXCEPT (gerado_em) FROM {M}.contrato_colunas ORDER BY fonte, coluna"),
        "resumo": consultar(f"SELECT * EXCEPT (gerado_em) FROM {R}.resumo_conjuntos"),
        "validacao": consultar(f"SELECT * EXCEPT (validado_em) FROM {R}.validacao_features"),
        "perfil": consultar(f"SELECT * EXCEPT (gerado_em) FROM {R}.perfil_features ORDER BY conjunto, feature"),
        "categorias": consultar(f"SELECT feature, rank, valor, frequencia, pct FROM {R}.perfil_features_categorias ORDER BY feature, rank"),
        "dicionario": consultar(f"SELECT * FROM {M}.dicionario_features ORDER BY conjunto, feature"),
        "cobertura": consultar(cobertura_sql),
        "corte": [consultar(sql_corte(n, c))[0] for n, c in cfg.CONJUNTOS_FEATURES.items()],
        "base": consultar(f"SELECT COUNT(*) AS linhas, COUNT(DISTINCT case_id) AS casos, SUM(target) AS maus FROM {G}.base_features")[0],
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(dados, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"gravado {SAIDA} ({SAIDA.stat().st_size / 1024:.0f} KB)")
    for k, v in dados.items():
        if isinstance(v, list):
            print(f"  {k}: {len(v)} linhas")


if __name__ == "__main__":
    main()
