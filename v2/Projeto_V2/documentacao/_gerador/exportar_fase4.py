"""
Dados da Fase 4: dashboard publicado e última execução bem-sucedida do Job ponta a ponta.

    py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase4.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from dbsql import _api, consultar  # noqa: E402
from exportar_fase1 import execucao_job  # noqa: E402

SAIDA = AQUI.parent / "fase_4" / "dados_fase4.json"
HOST = "https://dbc-1368c82e-501c.cloud.databricks.com"


def main():
    dados = {"gerado_em": datetime.now(timezone.utc).isoformat()}
    paineis = _api("get", "/api/2.0/lakeview/dashboards?page_size=100").get("dashboards", [])
    painel = next((p for p in paineis if "TCC V2" in p.get("display_name", "")), None)
    if painel:
        dados["dashboard"] = {"id": painel["dashboard_id"], "nome": painel["display_name"],
                              "url": f"{HOST}/dashboardsv3/{painel['dashboard_id']}/published"}
    try:
        dados["ponta_a_ponta"] = execucao_job("tcc_v2_ponta_a_ponta", "fase3")
    except Exception as erro:  # noqa: BLE001  ainda não houve execução completa
        dados["ponta_a_ponta"] = None
        print("sem execução ponta a ponta concluída:", erro)
    # Métricas e modelos após a execução ponta a ponta: comparados com os da Fase 3 documentada.
    dados["metricas_reexecucao"] = consultar(
        "SELECT modelo, recorte, n, auc, gini, ks FROM workspace.tcc_relatorios.metricas_particao ORDER BY modelo, recorte")
    dados["modelos_reexecucao"] = consultar(
        "SELECT modelo, nome_uc, versao, alias, n_variaveis FROM workspace.tcc_ml.modelos_registrados ORDER BY modelo")
    dados["base_reexecucao"] = consultar(
        "SELECT (SELECT COUNT(*) FROM workspace.tcc_bronze.credit_bureau_a_2) AS linhas_a2, "
        "(SELECT COUNT(*) FROM workspace.tcc_gold.base_features) AS linhas_base, "
        "(SELECT COUNT(*) FROM workspace.tcc_ml.coeficientes) AS vars_scorecard")[0]
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(dados, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(dados, ensure_ascii=False, indent=1, default=str)[:1500])


if __name__ == "__main__":
    main()
