"""
Baixa os dados brutos da competição pública do Kaggle
"Home Credit - Credit Risk Model Stability" para RAW_DIR (ver src/tgb/config.py).

Pré-requisitos:
    1. pip install kaggle
    2. Token da API em ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token)
    3. Aceitar as regras da competição em
       https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/rules

Uso:
    python scripts/download_data.py            # só parquet_files + feature_definitions.csv
    python scripts/download_data.py --csv      # inclui também csv_files (~24 GB descompactados)
"""

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tgb.config import RAW_DIR  # noqa: E402

COMPETICAO = "home-credit-credit-risk-model-stability"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", action="store_true", help="extrai também os arquivos CSV")
    ap.add_argument("--manter-zip", action="store_true", help="não apaga o .zip após extrair")
    args = ap.parse_args()

    from kaggle.api.kaggle_api_extended import KaggleApi

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / f"{COMPETICAO}.zip"

    if not zip_path.exists():
        api = KaggleApi()
        api.authenticate()
        print(f"Baixando {COMPETICAO} para {RAW_DIR} ...")
        api.competition_download_files(COMPETICAO, path=str(RAW_DIR), quiet=False)

    prefixos = ("parquet_files/", "feature_definitions.csv", "sample_submission.csv")
    if args.csv:
        prefixos += ("csv_files/",)

    with zipfile.ZipFile(zip_path) as zf:
        membros = [m for m in zf.namelist() if m.startswith(prefixos)]
        print(f"Extraindo {len(membros)} arquivos ...")
        zf.extractall(RAW_DIR, members=membros)

    if not args.manter_zip:
        zip_path.unlink()
    print(f"Pronto: {RAW_DIR}")


if __name__ == "__main__":
    main()
