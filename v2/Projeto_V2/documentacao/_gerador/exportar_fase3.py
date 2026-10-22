"""
Baixa do Databricks tudo o que a documentação da Fase 3 usa e grava em
`documentacao/fase_3/dados_fase3.json`.

    py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase3.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from dbsql import consultar  # noqa: E402
from exportar_fase1 import execucao_job  # noqa: E402

R, M, G = "workspace.tcc_relatorios", "workspace.tcc_ml", "workspace.tcc_gold"
SAIDA = AQUI.parent / "fase_3" / "dados_fase3.json"


def tabela(nome, ordem="1"):
    return consultar(f"SELECT * EXCEPT (gerado_em) FROM {nome} ORDER BY {ordem}")


def main():
    dados = {
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        # binning e modelos principais vêm da última execução completa; os adicionais podem ter rodado depois com --only
        "execucao": execucao_job("tcc_v2_fase3", "modelos"),
        "execucao_adicionais": execucao_job("tcc_v2_fase3", "modelos_adicionais"),
        "funil": tabela(f"{M}.funil_selecao", "iv_decis DESC NULLS LAST"),
        "regras": tabela(f"{M}.binning_regras", "iv DESC"),
        "coeficientes": tabela(f"{M}.coeficientes", "iv DESC"),
        "modelos": tabela(f"{M}.modelos_registrados", "modelo"),
        "historico_logistica": tabela(f"{R}.historico_logistica", "n_variaveis_antes DESC"),
        "importancia_xgb": tabela(f"{R}.importancia_xgb", "shap_medio_abs DESC"),
        "metricas": tabela(f"{R}.metricas_particao", "modelo, recorte"),
        "safras": tabela(f"{R}.metricas_safra", "modelo, recorte, MONTH"),
        "semanas": tabela(f"{R}.metricas_semana", "modelo, recorte, WEEK_NUM"),
        "estabilidade": tabela(f"{R}.estabilidade_competicao", "modelo, recorte"),
        "psi": tabela(f"{R}.psi_score", "modelo, recorte"),
        "psi_decis": tabela(f"{R}.psi_score_decis", "modelo, recorte, bin"),
        "csi": tabela(f"{R}.csi_variaveis", "csi DESC"),
        "calibracao": tabela(f"{R}.calibracao", "modelo, recorte"),
        "calibracao_decis": tabela(f"{R}.calibracao_decis", "modelo, recorte, decil"),
        "faixas": tabela(f"{R}.faixas_score", "recorte, faixa"),
        "checagens": tabela(f"{R}.checagens_modelo", "modelo, checagem"),
        "comparacao": tabela(f"{R}.comparacao_modelos", "modelo, recorte"),
        "importancia_adicionais": tabela(f"{R}.importancia_modelos_adicionais", "modelo, importancia DESC"),
        "base": consultar(f"SELECT COUNT(*) AS linhas, COUNT(DISTINCT case_id) AS casos, SUM(target) AS maus, "
                          f"MIN(score_scorecard) AS score_min, MAX(score_scorecard) AS score_max FROM {G}.dados_com_score")[0],
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(dados, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"gravado {SAIDA} ({SAIDA.stat().st_size / 1024:.0f} KB)")
    for k, v in dados.items():
        if isinstance(v, list):
            print(f"  {k}: {len(v)} linhas")


if __name__ == "__main__":
    main()
