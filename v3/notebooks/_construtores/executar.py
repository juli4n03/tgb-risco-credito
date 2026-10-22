"""
Executa um notebook da V3 com nbclient (kernel data-science) e grava a cópia executada em v3/dados/execucoes/,
fora do git — o notebook versionado continua sem output, como pede a estilo-analise.

    ~/.claude-local/venvs/data-science/Scripts/python v3/notebooks/_construtores/executar.py <notebook.ipynb> [--ensaio]
"""

import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

caminho = Path(sys.argv[1]).resolve()
if "--ensaio" in sys.argv:
    os.environ["TGB_V3_ENSAIO"] = "1"
saida = caminho.parents[1] / "dados" / "execucoes" / (caminho.stem + ("_ensaio" if "--ensaio" in sys.argv else "") + ".ipynb")
saida.parent.mkdir(parents=True, exist_ok=True)

nb = nbformat.read(caminho, as_version=4)
cliente = NotebookClient(nb, timeout=None, kernel_name="data-science", resources={"metadata": {"path": str(caminho.parent)}})
t0 = time.time()
try:
    cliente.execute()
    status = 0
except CellExecutionError as erro:
    print(str(erro)[-4000:])
    status = 1
finally:
    nbformat.write(nb, saida)
print(f"{'OK' if status == 0 else 'FALHOU'} em {(time.time() - t0) / 60:.1f} min; cópia executada: {saida}")
sys.exit(status)
