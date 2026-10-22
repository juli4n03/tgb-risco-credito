"""
Monta `tcc_v2.lvdash.json` (AI/BI dashboard) a partir de `consultas.sql`.

Cada consulta começa com uma linha `-- ds_<nome>`. O dashboard é publicado pelo bundle
(`resources/tcc_v2.dashboard.yml`), com catálogo e schema padrão `workspace.tcc_relatorios`.

    py -3.12 Projeto_V2/dashboard/gerar_dashboard.py
"""

import json
import re
from pathlib import Path

AQUI = Path(__file__).resolve().parent
TEXTO = (AQUI / "consultas.sql").read_text(encoding="utf-8")
CONSULTAS = {m.group(1): m.group(2).strip().rstrip(";")
             for m in re.finditer(r"^-- (ds_\w+)\n(.*?)(?=^-- ds_|\Z)", TEXTO, flags=re.S | re.M)}


def dataset(nome, titulo):
    linhas = [l + "\n" for l in CONSULTAS[nome].splitlines()]
    return {"name": nome, "displayName": titulo, "queryLines": linhas}


def campos(*nomes):
    return [{"name": n, "expression": f"`{n}`"} for n in nomes]


def consulta(ds, *nomes):
    return [{"name": "main_query", "query": {"datasetName": ds, "fields": campos(*nomes), "disaggregated": True}}]


def texto(nome, md, x, y, w, h):
    return {"widget": {"name": nome, "multilineTextboxSpec": {"lines": [l + "\n" for l in md.splitlines()]}},
            "position": {"x": x, "y": y, "width": w, "height": h}}


def contador(nome, titulo, campo, fmt, x, y):
    formato = ({"type": "number-percent", "decimalPlaces": {"type": "exact", "places": 1}} if fmt == "pct"
               else {"type": "number-plain", "decimalPlaces": {"type": "exact", "places": 3 if fmt == "dec" else 0}})
    return {"widget": {"name": nome, "queries": consulta("ds_kpi", campo),
                       "spec": {"version": 2, "widgetType": "counter",
                                "encodings": {"value": {"fieldName": campo, "displayName": titulo, "format": formato}},
                                "frame": {"title": titulo, "showTitle": True}}},
            "position": {"x": x, "y": y, "width": 3, "height": 3}}


def tabela(nome, titulo, ds, colunas, x, y, w, h):
    return {"widget": {"name": nome, "queries": consulta(ds, *[c[0] for c in colunas]),
                       "spec": {"version": 2, "widgetType": "table",
                                "encodings": {"columns": [{"fieldName": c, "displayName": d, **({"format": f} if f else {})}
                                                          for c, d, f in colunas]},
                                "frame": {"title": titulo, "showTitle": True}}},
            "position": {"x": x, "y": y, "width": w, "height": h}}


def grafico(nome, titulo, tipo, ds, x_enc, y_enc, cor=None, extra=None, pos=(0, 0, 6, 6), descricao=None):
    nomes = [x_enc["fieldName"]] + ([f["fieldName"] for f in y_enc["fields"]] if "fields" in y_enc else [y_enc["fieldName"]])
    enc = {"x": x_enc, "y": y_enc}
    if cor:
        enc["color"] = cor
        nomes.append(cor["fieldName"])
    spec = {"version": 3, "widgetType": tipo, "encodings": enc,
            "frame": {"title": titulo, "showTitle": True, **({"description": descricao, "showDescription": True} if descricao else {})}}
    spec.update(extra or {})
    x, y, w, h = pos
    return {"widget": {"name": nome, "queries": consulta(ds, *nomes), "spec": spec},
            "position": {"x": x, "y": y, "width": w, "height": h}}


PCT = {"type": "number-percent", "decimalPlaces": {"type": "exact", "places": 2}}
DEC3 = {"type": "number-plain", "decimalPlaces": {"type": "exact", "places": 3}}
INT = {"type": "number-plain", "decimalPlaces": {"type": "exact", "places": 0}}
CAT = lambda f, d=None: {"fieldName": f, "scale": {"type": "categorical"}, **({"displayName": d} if d else {})}  # noqa: E731
QNT = lambda f, d=None, fmt=None: {"fieldName": f, "scale": {"type": "quantitative"}, **({"displayName": d} if d else {}),  # noqa: E731
                                   **({"format": fmt} if fmt else {})}

pagina1 = [
    texto("titulo", "# TCC V2 — risco de crédito (Home Credit)", 0, 0, 12, 1),
    texto("subtitulo", "Scorecard WoE (**champion**), XGBoost monotônico (**challenger**) e XGBoost sem restrição (referência) avaliados no holdout de 2020 (OOT_A = jan–mar, OOT_B = abr–out). "
                       "**PD maior = mais risco**; faixa A = menor risco.", 0, 1, 12, 1),
    contador("kpi-gini-sc", "Gini OOT · scorecard", "gini_scorecard_oot", "dec", 0, 2),
    contador("kpi-gini-xgb", "Gini OOT · XGBoost monotônico", "gini_xgboost_oot", "dec", 3, 2),
    contador("kpi-ks-sc", "KS OOT · scorecard", "ks_scorecard_oot", "dec", 6, 2),
    contador("kpi-casos", "Casos no holdout", "casos_oot", "int", 9, 2),
    grafico("gini-semana", "Gini por semana no holdout", "line", "ds_semana", QNT("semana", "Semana (WEEK_NUM)"),
            QNT("gini", "Gini", DEC3), CAT("modelo", "Modelo"), pos=(0, 5, 6, 6),
            descricao="Série usada na métrica de estabilidade da competição"),
    grafico("gini-safra", "Gini por safra (OOS em 2019, holdout em 2020)", "line", "ds_safra",
            {"fieldName": "safra", "scale": {"type": "temporal"}, "displayName": "Safra"}, QNT("gini", "Gini", DEC3),
            CAT("modelo", "Modelo"), pos=(6, 5, 6, 6)),
    grafico("faixas", "Taxa de maus por faixa do scorecard", "bar", "ds_faixas",
            {"fieldName": "faixa", "scale": {"type": "categorical", "sort": {"by": "custom-order", "orderedValues": list("ABCDEFGHIJ")}},
             "displayName": "Faixa (A = menor risco)"},
            QNT("taxa_maus", "Taxa de maus", PCT), CAT("recorte", "Recorte"), extra={"mark": {"layout": "group"}}, pos=(0, 11, 6, 6)),
    grafico("calibracao", "Calibração do scorecard no holdout (decis de PD)", "line", "ds_calibracao",
            QNT("decil", "Decil de PD (10 = mais risco)"),
            {"scale": {"type": "quantitative"}, "fields": [{"fieldName": "pd_media", "displayName": "PD média (esperada)"},
                                                          {"fieldName": "taxa_observada", "displayName": "Taxa observada"}],
             "format": PCT}, pos=(6, 11, 6, 6)),
    tabela("metricas", "Métricas por partição (IC 95% por bootstrap)", "ds_particao", [
        ("modelo", "Modelo", None), ("recorte", "Recorte", None), ("casos", "Casos", INT), ("taxa_maus", "Taxa de maus", PCT),
        ("auc", "AUC", DEC3), ("gini", "Gini", DEC3), ("gini_inf", "Gini IC inf.", DEC3), ("gini_sup", "Gini IC sup.", DEC3),
        ("ks", "KS", DEC3)], 0, 17, 12, 6),
]

pagina2 = [
    texto("titulo2", "# Estabilidade, população e checagens", 0, 0, 12, 1),
    tabela("estabilidade", "Métrica de estabilidade da competição", "ds_estabilidade", [
        ("modelo", "Modelo", None), ("recorte", "Semanas de", None), ("media_gini", "Gini médio", DEC3),
        ("inclinacao", "Inclinação", {"type": "number-plain", "decimalPlaces": {"type": "exact", "places": 5}}),
        ("dp_residuos", "dp resíduos", DEC3), ("metrica", "Métrica", DEC3), ("semanas", "Semanas", INT)], 0, 1, 12, 4),
    grafico("csi", "Maiores CSI das variáveis do scorecard (DES × holdout)", "bar", "ds_csi",
            {"fieldName": "csi", "scale": {"type": "quantitative"}, "displayName": "CSI", "format": DEC3},
            {"fieldName": "variavel", "scale": {"type": "categorical", "sort": {"by": "value"}}, "displayName": "Variável · recorte"},
            pos=(0, 5, 6, 7), descricao="< 0,10 estável; 0,10–0,25 atenção; > 0,25 mudança"),
    grafico("volumetria", "Casos por safra e partição", "bar", "ds_volumetria",
            {"fieldName": "safra", "scale": {"type": "temporal"}, "displayName": "Safra"}, QNT("casos", "Casos", INT),
            CAT("particao", "Partição"), pos=(6, 5, 6, 7)),
    tabela("checagens", "Checagens (skill data-science)", "ds_checagens", [
        ("modelo", "Modelo", None), ("checagem", "Checagem", None), ("valor", "Valor", DEC3), ("resultado", "Resultado", None)],
           0, 12, 12, 5),
]

painel = {
    "datasets": [
        dataset("ds_kpi", "KPIs do holdout"), dataset("ds_particao", "Métricas por partição"), dataset("ds_semana", "Gini por semana"),
        dataset("ds_safra", "Métricas por safra"), dataset("ds_faixas", "Faixas de score"), dataset("ds_estabilidade", "Estabilidade"),
        dataset("ds_csi", "CSI"), dataset("ds_calibracao", "Calibração"), dataset("ds_volumetria", "Volumetria"),
        dataset("ds_checagens", "Checagens"),
    ],
    "pages": [
        {"name": "desempenho", "displayName": "Desempenho", "pageType": "PAGE_TYPE_CANVAS", "layoutVersion": "GRID_V1", "layout": pagina1},
        {"name": "estabilidade", "displayName": "Estabilidade e dados", "pageType": "PAGE_TYPE_CANVAS", "layoutVersion": "GRID_V1",
         "layout": pagina2},
    ],
    "uiSettings": {"theme": {
        "canvasBackgroundColor": {"light": "#FCFCFB", "dark": "#1A1A19"},
        "widgetBackgroundColor": {"light": "#FFFFFF", "dark": "#11171C"},
        "widgetBorderColor": {"light": "#FFFFFF", "dark": "#11171C"},
        "fontColor": {"light": "#11171C", "dark": "#E8ECF0"},
        "selectionColor": {"light": "#2272B4", "dark": "#8ACAFF"},
        "visualizationColors": ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"],
        "widgetHeaderAlignment": "LEFT",
    }},
}

(AQUI / "tcc_v2.lvdash.json").write_text(json.dumps(painel, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(painel['datasets'])} datasets, {sum(len(p['layout']) for p in painel['pages'])} widgets")
