"""
Onde estão as skills do kit `claude-agents` e os pacotes delas, e em que versão.

A V3 usa o kit a partir de um clone local fixado num commit (não roda o install.sh, que trocaria o ~/.claude da máquina).
`confere()` falha cedo se o clone, o commit ou os pacotes não batem com o que a V3 foi escrita para usar.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

KIT = Path(os.environ.get("CLAUDE_AGENTS_DIR", Path.home() / "Desktop/Projetos/GitHub/claude-agents"))
KIT_COMMIT = "9e12ba9"                     # Merge PR #2: skill data-science com Yggdrasil fixado
SKILLS = KIT / "claude" / "skills"
DATA_PROFILER = SKILLS / "data-profiler" / "pacote"
CHECK_NB = KIT / "claude" / "hooks" / "check_nb.py"
VENV_DS = Path.home() / ".claude-local" / "venvs" / "data-science"
PYTHON_DS = VENV_DS / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

# No Databricks serverless o data_profiler é instalado direto do GitHub (repositório público), no mesmo commit.
PIP_DATA_PROFILER = ("data-profiler @ git+https://github.com/juli4n03/claude-agents.git@"
                     f"{KIT_COMMIT}#subdirectory=claude/skills/data-profiler/pacote")
YGGDRASIL_VERSAO = "0.0.22"

# Dados da V3 ficam fora do git, no Drive (regra do projeto: código local + GitHub, dados em G:\Meu Drive\Projetos\<Projeto>).
_DRIVE = Path("G:/Meu Drive/Projetos/TCC_Risco_Credito/dados/v3")
DIR_DADOS = Path(os.environ.get("TGB_V3_DADOS") or (_DRIVE if _DRIVE.parent.exists() else Path(__file__).resolve().parents[1] / "dados"))


def confere() -> dict:
    """Confere clone, commit e versões; devolve o que encontrou (vai para os relatórios)."""
    assert KIT.is_dir(), f"clone do claude-agents não encontrado em {KIT} (defina CLAUDE_AGENTS_DIR)"
    commit = subprocess.run(["git", "-C", str(KIT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert commit.startswith(KIT_COMMIT[:7]), f"claude-agents em {commit}, a V3 espera {KIT_COMMIT}"
    if str(DATA_PROFILER) not in sys.path:
        sys.path.insert(0, str(DATA_PROFILER))
    import data_profiler
    versoes = {"claude_agents": commit, "data_profiler": data_profiler.__version__}
    try:
        import yggdrasil
        versoes["yggdrasil"] = yggdrasil.__version__
        assert yggdrasil.__version__ == YGGDRASIL_VERSAO, f"Yggdrasil {yggdrasil.__version__}, esperado {YGGDRASIL_VERSAO}"
    except ImportError:
        versoes["yggdrasil"] = None        # fora do venv da skill (ex.: Databricks): só o data_profiler é usado
    try:
        import credit_analytics  # noqa: F401
        versoes["credit_analytics"] = "instalado"
    except ImportError:
        versoes["credit_analytics"] = None
    return versoes
