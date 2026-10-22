"""
Registra o ambiente da V3 (versões do kit e dos pacotes, resultado dos testes das skills) em
`documentacao/fase_3_0/ambiente.json`. Roda no venv da skill data-science.

    ~/.claude-local/venvs/data-science/Scripts/python v3/documentacao/_gerador/exportar_fase_3_0.py
"""

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

V3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V3.parent))
from v3.lib import kit  # noqa: E402

CREDIT_ANALYTICS = kit.KIT.parent / "credit-analytics"
SAIDA = V3 / "documentacao" / "fase_3_0" / "ambiente.json"
PACOTES = ["polars", "pandas", "numpy", "scikit-learn", "mlflow", "lightgbm", "xgboost", "optuna", "optbinning", "shap",
           "pyarrow", "nbformat", "nbclient", "ipykernel"]


def pytest(caminho: Path, *extra: str) -> dict:
    p = subprocess.run([sys.executable, "-m", "pytest", str(caminho), "-q", "-p", "no:cacheprovider", *extra],
                       capture_output=True, text=True, cwd=caminho.parent)
    final = (p.stdout.strip().splitlines() or [""])[-1]
    conta = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|deselected|error)", final)}
    return {"comando": f"pytest {caminho.name} {' '.join(extra)}".strip(), "resultado": final, **conta}


def main():
    dados = {
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "kit": kit.confere(),
        "kit_commit_esperado": kit.KIT_COMMIT,
        "pip_databricks": kit.PIP_DATA_PROFILER,
        "pacotes": {p: metadata.version(p) for p in PACOTES},
        "testes": {
            "credit_analytics": pytest(CREDIT_ANALYTICS / "tests"),
            "data_profiler": pytest(kit.DATA_PROFILER / "tests", "-m", "not spark"),
        },
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(dados["testes"], ensure_ascii=False))


if __name__ == "__main__":
    main()
