"""
Testes de tcc_config, sem Spark.

    py -3.12 -m pytest tests            (com pytest instalado)
    py -3.12 tests/test_tcc_config.py   (sem pytest)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Projeto_V2" / "pipeline"))

import tcc_config as cfg  # noqa: E402


def test_nomes_unity_catalog():
    assert cfg.schema("bronze") == "workspace.tcc_bronze"
    assert cfg.tabela("silver", "spine") == "workspace.tcc_silver.spine"
    assert cfg.tabela("bronze", "deposit_1", catalogo="outro", prefixo="x") == "outro.x_bronze.deposit_1"


def test_camada_invalida():
    try:
        cfg.schema("platina")
    except ValueError:
        return
    raise AssertionError("camada inválida deveria levantar ValueError")


def test_resolver_fontes():
    assert cfg.resolver_fontes("todas") == list(cfg.FONTES)
    assert cfg.resolver_fontes("") == list(cfg.FONTES)
    assert cfg.resolver_fontes(" deposit_1 , other_1 ") == ["deposit_1", "other_1"]
    try:
        cfg.resolver_fontes("deposit_1,tax_registry_a")
    except ValueError as erro:
        assert "tax_registry_a" in str(erro)
    else:
        raise AssertionError("fonte inexistente deveria levantar ValueError")


def test_fontes_cobrem_os_arquivos_do_kaggle():
    # 17 fontes, uma por tabela do Kaggle (tax_registry a/b/c separadas: ENG-13)
    assert len(cfg.FONTES) == 17
    assert {"tax_registry_a_1", "tax_registry_b_1", "tax_registry_c_1"} <= set(cfg.FONTES)
    assert cfg.origem("credit_bureau_a_2").endswith("/train/train_credit_bureau_a_2_*.parquet")


def test_tipo_alvo_datas():
    assert cfg.tipo_alvo("date_decision", "string") == "date"
    assert cfg.tipo_alvo("creationdate_885D", "string") == "date"
    assert cfg.tipo_alvo("creationdate_885D", "date") is None       # já é date
    assert cfg.tipo_alvo("credlmt_230A", "double") is None
    assert cfg.tipo_alvo("description_5085714M", "string") is None   # categórica
    assert cfg.tipo_alvo("pmts_dpd_1073P", "double") is None
    assert cfg.tipo_alvo("num_group1", "bigint") is None
    assert cfg.tipo_alvo("WEEK_NUM", "bigint") is None


def test_dicionario():
    dicionario = cfg.carregar_dicionario()
    assert len(dicionario) == 465
    assert dicionario["actualdpd_943P"].startswith("Days Past Due")


def test_periodo():
    assert cfg.periodo(201901) == "DEV"
    assert cfg.periodo(201912) == "DEV"
    assert cfg.periodo(202001) == "OOT_A"
    assert cfg.periodo(202003) == "OOT_A"
    assert cfg.periodo(202004) == "OOT_B"
    assert cfg.periodo(202010) == "OOT_B"


def test_fase2_nomes_e_slug():
    assert cfg.nome_feature("ap", "credamount_590A", "max", "6m") == "ap__credamount_590A__max__6m"
    assert cfg.nome_feature("ba", "n_registros") == "ba__n_registros"
    assert cfg.slug("PRIMARY_MOBILE") == "primary_mobile"
    assert cfg.slug("P33_145_161") == "p33_145_161"
    assert cfg.slug("a b/c") == "a_b_c"
    assert cfg.slug("") == "vazio"


def test_fase2_conjuntos_coerentes():
    prefixos = [c["prefixo"] for c in cfg.CONJUNTOS_FEATURES.values()]
    assert len(prefixos) == len(set(prefixos)), "prefixos repetidos geram nomes de feature iguais"
    usadas = {f for n in cfg.CONJUNTOS_FEATURES for f in cfg.fontes_do_conjunto(n)}
    assert usadas == set(cfg.FONTES) - {"train_base"}, "toda fonte (menos train_base) entra em algum conjunto"
    assert cfg.fontes_do_conjunto("fiscal_ac") == ["tax_registry_a_1", "tax_registry_c_1"]
    for fonte in list(cfg.COLUNAS_METADADO) + list(cfg.DATAS_PLANEJADAS):
        assert fonte in cfg.FONTES
    # metadado e data planejada são categorias exclusivas, e todas são datas (sufixo D)
    for fonte, cols in cfg.COLUNAS_METADADO.items():
        assert not set(cols) & set(cfg.DATAS_PLANEJADAS.get(fonte, []))
        assert all(cfg.eh_coluna_data(c) for c in cols)


if __name__ == "__main__":
    testes = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for teste in testes:
        teste()
        print(f"ok  {teste.__name__}")
    print(f"{len(testes)} testes passaram")
