"""
Copia os checkpoints de dados da pasta antiga do projeto para o layout novo
(definido em src/tgb/config.py), pronto para ficar no Google Drive.

Uso:
    python scripts/organizar_dados.py --origem "C:/caminho/antigo/TGB" [--destino "G:/Meu Drive/TCC/dados"]
        [--com-brutos] [--dry-run]

Sem --destino, usa TGB_DATA_DIR (variável de ambiente ou .env).
Arquivos .crc do Spark não são copiados. Nada é apagado na origem.
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tgb import config  # noqa: E402

# pasta antiga (relativa à origem) -> destino (relativo à raiz de dados)
CHECKPOINTS = {
    "00 - Dados/parquet_files/train/Tabela_Base_Estratificada": config.AMOSTRA_ESTRATIFICADA,
    "03 - Features/05 - Features completas/applrev/applrev_completa": config.FEATURES_COMPLETAS / "applrev" / "applrev_completa",
    "03 - Features/05 - Features completas/bureau_b1": config.FEATURES_COMPLETAS / "bureau_b1",
    "03 - Features/05 - Features completas/bureau_b2": config.FEATURES_COMPLETAS / "bureau_b2",
    "03 - Features/05 - Features completas/person": config.FEATURES_COMPLETAS / "person",
    "03 - Features/05 - Features completas/static": config.FEATURES_COMPLETAS / "static",
    "03 - Features/05 - Features completas/static_cb": config.FEATURES_COMPLETAS / "static_cb",
    "03 - Features/05 - Features completas/tax_registry": config.FEATURES_COMPLETAS / "tax_registry",
    "04 - Base Final/00 - Dados/base join 7": config.BASE_FINAL / "base_join_7",
    "03 - Features/05 - Base Tratada/00 - Dados": config.BASE_TRATADA,
    "06 - Categorizando variáveis/00 - Dados": config.BASE_CATEGORIZADA,
    "08 - Base para Modelagem/00 - Base Modelagem": config.BASE_MODELAGEM,
    "08 - Base para Modelagem/01 - Base Modelagem Tratada": config.BASE_MODELAGEM_TRATADA,
    "09 - Estimacação de Modelos/03 - Alinhamento de Modelo/dados_com_score": config.DADOS_COM_SCORE,
}

BRUTOS = {
    "00 - Dados/parquet_files/train": config.RAW_TRAIN,
    "00 - Dados/parquet_files/test": config.RAW_TEST,
    "00 - Dados/feature_definitions.csv": config.RAW_DIR / "feature_definitions.csv",
}


def arquivos(origem: Path):
    if origem.is_file():
        yield origem, Path()
        return
    for f in origem.rglob("*"):
        if f.is_file() and f.suffix != ".crc" and "Tabela_Base_Estratificada" not in f.relative_to(origem).parts:
            yield f, f.relative_to(origem)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origem", required=True, type=Path, help="pasta antiga do projeto (a que contém '00 - Dados')")
    ap.add_argument("--destino", type=Path, default=config.DATA_DIR, help=f"raiz dos dados (padrão: {config.DATA_DIR})")
    ap.add_argument("--com-brutos", action="store_true", help="também copia os parquets brutos do Kaggle (~1,3 GB)")
    ap.add_argument("--dry-run", action="store_true", help="só mostra o que seria copiado")
    args = ap.parse_args()

    mapa = dict(CHECKPOINTS, **(BRUTOS if args.com_brutos else {}))
    total = 0
    for rel_origem, destino_cfg in mapa.items():
        origem = args.origem / rel_origem
        destino = args.destino / destino_cfg.relative_to(config.DATA_DIR)
        if not origem.exists():
            print(f"[AUSENTE] {rel_origem}")
            continue
        lista = list(arquivos(origem))
        tamanho = sum(f.stat().st_size for f, _ in lista)
        total += tamanho
        print(f"{tamanho / 1e6:9.1f} MB  {rel_origem}  ->  {destino}")
        if args.dry_run:
            continue
        for f, rel in lista:
            alvo = destino / rel if rel.parts else destino
            if alvo.exists() and alvo.stat().st_size == f.stat().st_size:
                continue
            alvo.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, alvo)
    print(f"\nTotal: {total / 1e9:.2f} GB {'(simulação)' if args.dry_run else 'copiados'}")


if __name__ == "__main__":
    main()
