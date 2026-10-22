"""
Roda a V3 local em sequência (triagem → modelagem → economia) e regenera a documentação. Para no primeiro notebook que falhar.

    ~/.claude-local/venvs/data-science/Scripts/python v3/notebooks/_construtores/rodar_tudo.py
"""

import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
NOTEBOOKS = ["20261022_triagem_data_profiler.ipynb", "20261022_modelagem_yggdrasil.ipynb", "20261022_economia_credito.ipynb"]

for nb in NOTEBOOKS:
    t0 = time.time()
    r = subprocess.run([sys.executable, str(AQUI / "executar.py"), str(AQUI.parent / nb)], capture_output=True, text=True, encoding="utf-8")
    ultima = (r.stdout.strip().splitlines() or [""])[-1]
    print(f"{nb}: {'OK' if r.returncode == 0 else 'FALHOU'} em {(time.time() - t0) / 60:.1f} min | {ultima}", flush=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        sys.exit(1)
for gerador in ("gerar_fase_3_0.py", "gerar_v3.py"):
    r = subprocess.run(["py", "-3.13", "-I", str(RAIZ / "v3" / "documentacao" / "_gerador" / gerador)], capture_output=True, text=True, encoding="utf-8")
    print(f"{gerador}: rc={r.returncode} {r.stderr[-1500:] if r.returncode else ''}", flush=True)
