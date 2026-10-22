"""
Gera a documentação da Fase 3 a partir de `fase_3/dados_fase3.json`:

    fase_3/fase3_relatorio.html     relatório (funil, binning, modelos, avaliação)
    fase_3/fase3_grafo.html         grafo interativo
    fase_3/fase3_grafo.excalidraw   o mesmo grafo para o Excalidraw

    py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase3.py
    py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase3.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grafo import Aresta, Grafo, Grupo, No  # noqa: E402
from relatorio import (barras_empilhadas, barras_horizontais, cartoes, compacto, e, legenda, linhas,  # noqa: E402
                       mes, num, pagina, pct, tabela)

PASTA = Path(__file__).resolve().parents[1] / "fase_3"
D = json.loads((PASTA / "dados_fase3.json").read_text(encoding="utf-8"))
EXEC = D["execucao"]
EXEC_ADIC = D.get("execucao_adicionais") or EXEC
# duração por task: execução completa, sobreposta pelas tasks que rodaram de fato na execução dos adicionais
DUR = {x["task"]: x["duracao_min"] for x in EXEC["tasks"] if x["estado"] == "SUCCESS"}
DUR.update({x["task"]: x["duracao_min"] for x in EXEC_ADIC["tasks"] if x["estado"] == "SUCCESS"})
TEMPO_JOB = sum(DUR.values())
FUNIL = D["funil"]
REGRAS = {r["feature"]: r for r in D["regras"]}
COEF = D["coeficientes"]
VARS = [c["feature"] for c in COEF]
MOD = {m["modelo"]: m for m in D["modelos"]}
MET = {(m["modelo"], m["recorte"]): m for m in D["metricas"]}
CAL = {(c["modelo"], c["recorte"]): c for c in D["calibracao"]}
EST = {(x["modelo"], x["recorte"]): x for x in D["estabilidade"]}
PSI = {(p["modelo"], p["recorte"]): p["psi"] for p in D["psi"]}
NOME = {"scorecard": "Scorecard (logística WoE)", "xgboost_mono": "XGBoost monotônico", "xgboost": "XGBoost sem restrição",
        "lightgbm_mono": "LightGBM monotônico", "catboost": "CatBoost", "ebm": "EBM"}
COR = {"scorecard": "--serie-1", "xgboost_mono": "--serie-2", "xgboost": "--serie-3", "lightgbm_mono": "--serie-4",
       "catboost": "--serie-5", "ebm": "--serie-7"}
# Desafiante: o XGBoost monotônico (skill data-science); dados antigos só têm o XGBoost sem restrição.
MODELOS = [m for m in ("scorecard", "xgboost_mono", "xgboost", "lightgbm_mono", "catboost", "ebm") if m in MOD]
PRINCIPAIS = [m for m in ("scorecard", "xgboost_mono", "xgboost") if m in MOD]   # séries dos gráficos
DESAFIANTE = "xgboost_mono" if "xgboost_mono" in MOD else "xgboost"
ETAPAS = [
    ("1_cobertura", "1. Cobertura em DES < 5%"),
    ("2_estabilidade_cobertura", "2. Cobertura instável 2019-S1 × S2"),
    ("3_iv_decis", "3. IV por decis < 0,02"),
    ("3_top_iv", "3. Fora do top 250"),
    ("4_binning", "4. IV do binning ótimo < 0,02"),
    ("5_psi_des", "5. PSI 2019-S1 × S2 > 0,10"),
    ("6_correlacao", "6. Correlação de WoE > 0,70"),
    ("6_top60", "6. Fora do top 60"),
    ("7_logistica", "7. Eliminação na logística"),
    ("no_scorecard", "No scorecard"),
]


def gini(modelo, r):
    return MET[(modelo, r)]["gini"]


def ci(modelo, r, k="gini"):
    m = MET[(modelo, r)]
    if m.get(f"{k}_inf") is None:
        return "—"
    return f"[{num(m[f'{k}_inf'], 3)}; {num(m[f'{k}_sup'], 3)}]"


def leitura_psi(v):
    return "estável" if v < 0.10 else ("atenção" if v < 0.25 else "mudança")


# ===========================================================================
# Seções
# ===========================================================================

def secao_resumo():
    sc_ok = all(c["ok"] for c in D["checagens"])
    h = cartoes([
        ("Variáveis no scorecard", str(len(VARS)), f"de {num(len(FUNIL))} features avaliadas"),
        ("Gini OOT · scorecard", num(gini("scorecard", "OOT"), 3), f"IC 95% {ci('scorecard', 'OOT')}"),
        (f"Gini OOT · {NOME[DESAFIANTE]}", num(gini(DESAFIANTE, "OOT"), 3), f"IC 95% {ci(DESAFIANTE, 'OOT')}"),
        ("KS OOT · scorecard", num(MET[('scorecard', 'OOT')]['ks'], 3), f"{NOME[DESAFIANTE]}: {num(MET[(DESAFIANTE, 'OOT')]['ks'], 3)}"),
        ("Estabilidade (competição)", num(EST[('scorecard', 'OOT (holdout)')]['metrica'], 3), f"{NOME[DESAFIANTE]}: {num(EST[(DESAFIANTE, 'OOT (holdout)')]['metrica'], 3)}"),
        ("Tempo do Job", f"{num(TEMPO_JOB, 1)} min", "binning + modelos + adicionais + avaliação"),
    ])
    falhas = [c for c in D["checagens"] if not c["ok"]]
    melhor = max(MODELOS, key=lambda m: gini(m, "OOT"))
    dif = gini(DESAFIANTE, "OOT") - gini("scorecard", "OOT")
    sem_restricao = f" e o XGBoost sem restrição {num(gini('xgboost', 'OOT'), 3)}" if DESAFIANTE != "xgboost" else ""
    h += f"""<div class="caixa {'ok' if sc_ok else ''}"><p><strong>Checagens da skill <code>data-science</code>:</strong>
{len(D['checagens']) - len(falhas)} de {len(D['checagens'])} passaram.
{'Falharam: ' + ', '.join(f"<code>{c['modelo']}.{c['checagem']}</code>" for c in falhas) + ' (ver seção 9).' if falhas else ''}</p></div>
<h3>Resultado</h3>
<ul>
<li><strong>O número do TCC é o do holdout (OOT, 2020)</strong>: o scorecard tem Gini {num(gini('scorecard', 'OOT'), 3)}
(OOT_A {num(gini('scorecard', 'OOT_A'), 3)}, OOT_B {num(gini('scorecard', 'OOT_B'), 3)}), o {NOME[DESAFIANTE]}
{num(gini(DESAFIANTE, 'OOT'), 3)}{sem_restricao}. O {NOME[melhor]} discrimina melhor no holdout; o desafiante fica
{num(abs(dif), 3)} ponto de Gini {'acima' if dif > 0 else 'abaixo'} do scorecard.</li>
<li>O scorecard tem {len(VARS)} variáveis, todas com coeficiente negativo sobre o WoE (WoE alto = risco baixo), VIF ≤ 5 e p-valor
≤ 0,05. Ele é o modelo <code>@champion</code> no Unity Catalog porque o TCC é sobre regressão logística e cada pontuação é
explicável; o {NOME[DESAFIANTE]} fica como <code>@challenger</code>{' (a skill data-science pede boosting com monotonicidade para comitê) e o XGBoost sem restrição como referência (<code>@sem_restricao</code>)' if DESAFIANTE != 'xgboost' else ''}.</li>
<li>Em DES o Gini do scorecard é {num(gini('scorecard', 'DES'), 3)} e na OOS {num(gini('scorecard', 'OOS'), 3)}
({'praticamente iguais: sem sinal de sobreajuste' if abs(gini('scorecard', 'DES') - gini('scorecard', 'OOS')) < 0.01 else 'diferença que indica algum sobreajuste'}).
Da OOS para o OOT a variação é de {num(gini('scorecard', 'OOT') - gini('scorecard', 'OOS'), 3)}: é o efeito da mudança de período.</li>
<li>A V1 reportava AUC de treino 0,624 (Gini 0,248) e KS de teste 0,178, com grão errado e vazamento: não é comparável. O número da V2
é medido fora do tempo, sem vazamento.</li>
</ul>"""
    return h


def secao_feito():
    t = DUR
    h = tabela(["Task", "O que faz", "Grava", "Duração"], [
        ("<code>binning_selecao</code>", "Etapas 1 a 5 do funil (Spark + optbinning em DES); WoE de todas as partições",
         "<code>tcc_ml.binning_regras</code>, <code>funil_selecao</code>, <code>tcc_gold.base_woe</code>", f"{num(t.get('binning_selecao'), 1)} min"),
        ("<code>modelos</code>", "Etapas 6 e 7; logística statsmodels; XGBoost + Optuna; MLflow; registro no UC; escores",
         "<code>coeficientes</code>, <code>modelos_registrados</code>, <code>tcc_gold.dados_com_score</code>", f"{num(t.get('modelos'), 1)} min"),
        ("<code>modelos_adicionais</code>", "<code>for_each</code> sobre LightGBM monotônico, CatBoost e EBM (um de cada vez); cada iteração "
         "treina, registra no UC com <code>@candidato</code> e grava suas próprias tabelas",
         "<code>tcc_gold.pd_adicional_*</code>, <code>tcc_ml.registro_adicional_*</code>", f"{num(t.get('modelos_adicionais'), 1)} min"),
        ("<code>juntar_adicionais</code>", "Junta as PDs dos adicionais em <code>dados_com_score</code> (roda mesmo se um modelo falhar)",
         "<code>dados_com_score</code>, <code>importancia_modelos_adicionais</code>", f"{num(t.get('juntar_adicionais'), 1)} min"),
        ("<code>avaliacao</code>", "Discriminação com IC, estabilidade, PSI/CSI, calibração, escala e faixas, checagens",
         "13 tabelas em <code>tcc_relatorios</code>", f"{num(t.get('avaliacao'), 1)} min"),
    ], numericas=[3])
    ref_adic = ("" if EXEC_ADIC is EXEC else
                f"; modelos adicionais, junção e avaliação: run <code>{EXEC_ADIC['run_id']}</code> em "
                f"{EXEC_ADIC['inicio'][:16].replace('T', ' ')} UTC (repetição só dessas tasks com <code>--only</code>)")
    h += f"""<p class="sub">Execução de referência: binning e modelos principais no run <code>{EXEC['run_id']}</code> em
{EXEC['inicio'][:16].replace('T', ' ')} UTC{ref_adic}.</p>
<h3>Contrato das amostras (skill <code>data-science</code>)</h3>
{tabela(["Partição", "Papel", "Quem usa"], [
        ("DES (70% de 2019)", "ajuste", "binning, funil, coeficientes, árvores do XGBoost"),
        ("OOS (30% de 2019)", "validação no mesmo período", "early stopping e Optuna do XGBoost; métricas"),
        ("OOT_A (jan–mar/2020) e OOT_B (abr–out/2020)", "<strong>holdout</strong>, nunca visto", "só avaliação: é o número do TCC"),
    ])}
<h3>Skills e pacotes aplicados</h3>
<table><tbody>
<tr><td><strong>credit-analytics</strong></td><td>AUC por Mann-Whitney com ranks médios, Gini = 2·AUC − 1, KS pelas acumuladas, PSI por decis da
referência com piso 1e-6 e <code>ln</code>, tabela de calibração com IC normal: mesmas definições de
<code>credit_analytics.risk</code>, reescritas em <code>tcc_metricas.py</code> (o pacote é privado e tem contexto de empresa) e testadas
contra o <code>sklearn</code>.</td></tr>
<tr><td><strong>data-science</strong></td><td>Contrato DES/validação/holdout; WoE = ln(%bons/%maus); limites de IV (0,02 nulo, 0,50 suspeito) e
PSI (0,10/0,25); IC por bootstrap; slope e intercept de calibração; Hosmer-Lemeshow; mínimo de 100 casos por faixa; direção da escala
escrita em toda tabela. O motor Yggdrasil da skill não foi usado: ele exige <code>mlflow&lt;3</code> e o runtime serverless tem MLflow 3.</td></tr>
<tr><td><strong>revisor</strong></td><td>Revisão de correção com contexto limpo antes da execução: 6 apontamentos, todos corrigidos (serialização
no MLflow, KS com empates, semanas que misturavam DES/OOS/OOT, NaN × nulo, categorias com aspas, desempate do <code>max_by</code>).</td></tr>
</tbody></table>
<h3>Escala</h3>
<p><strong>PD maior = mais risco. Score maior = menor risco</strong>: 600 pontos para odds bons:maus de 50:1; +20 pontos dobram as odds (PDO 20).
Faixas A (menor risco) a J (maior risco) pelos decis do score em DES.</p>"""
    return h


def secao_funil():
    cont = Counter(f["etapa_saida"] or "aprovada" for f in FUNIL)
    linhas_ = [(r, num(cont.get(k, 0))) for k, r in ETAPAS if cont.get(k)]
    graf = barras_horizontais([r for k, r in ETAPAS if cont.get(k)], [cont[k] for k, _ in ETAPAS if cont.get(k)],
                              "Variáveis por etapa de saída", fmt=lambda v: num(v), maximo=max(cont.values()))
    suspeitas = [f for f in FUNIL if (f.get("iv") or 0) > 0.5]
    top = sorted((f for f in FUNIL if f.get("iv") is not None), key=lambda f: -f["iv"])[:60]
    return f"""<p>Todas as {num(len(FUNIL))} features da Fase 2 passam pelo funil; cada uma registra em <code>tcc_ml.funil_selecao</code> a etapa
em que saiu e o motivo. As etapas 1 a 6 só olham DES (a estabilidade compara os dois semestres de 2019).</p>
<div class="figura"><h4>Onde cada variável saiu</h4>{graf}</div>
{tabela(["Etapa", "Variáveis"], linhas_, numericas=[1])}
{'<div class="caixa"><p><strong>IV acima de 0,50 (suspeito pela skill):</strong> ' + ', '.join(f"<code>{f['feature']}</code> ({num(f['iv'], 3)})" for f in suspeitas) + '. Conferir se não é vazamento antes de usar.</p></div>' if suspeitas else '<p class="sub">Nenhuma variável com IV acima de 0,50 (limite de suspeita de vazamento da skill).</p>'}
<details><summary>As 60 variáveis de maior IV no binning ótimo</summary><div>
{tabela(["Feature", "Conjunto", "Tipo", "Cobertura DES", "IV (decis)", "IV (binning)", "PSI S1×S2", "Bins", "Saída"],
        [(f"<code>{f['feature']}</code>", f["conjunto"], f["tipo"], pct(f["cobertura_des"], 1), num(f["iv_decis"], 4), num(f["iv"], 4),
          num(f["psi_s1_s2"], 3), str(f["n_bins"] or ""), e(f["motivo"] or "aprovada")) for f in top],
        numericas=[3, 4, 5, 6, 7], classe="compacta", busca=True, id_="tab-funil")}</div></details>"""


def tabela_bins(f):
    r = REGRAS[f]
    splits, woe = json.loads(r["splits"]), json.loads(r["woe"])
    cont = json.loads(r["contagens"])            # bins 0..n-1, depois nulo (-1) e outros (-2)
    total = sum(b + m for b, m in cont)
    if r["tipo"] == "numerica":
        cortes = [-float("inf")] + splits + [float("inf")]
        rot = [f"[{compacto(cortes[i]) if i else '−∞'}; {compacto(cortes[i + 1]) if i + 1 < len(cortes) - 1 else '+∞'})"
               for i in range(len(splits) + 1)]
    else:
        rot = [", ".join(g[:4]) + (f" (+{len(g) - 4})" if len(g) > 4 else "") for g in splits]
    rot += ["nulo", "outros"]
    woes = woe + [r["woe_nulo"], r.get("woe_outros", 0.0)]
    out = []
    for nome, (b, m), w in zip(rot, cont, woes):
        n = b + m
        if n == 0:
            continue
        taxa = m / n
        out.append((e(nome), num(n), pct(n / total, 1), num(m),
                    f'<span class="barra-pct" style="width:{min(taxa / 0.12, 1) * 90:.0f}px"></span> {pct(taxa, 2)}', num(w, 3)))
    return tabela(["Bin", "Casos (DES)", "% casos", "Maus", "Taxa de maus", "WoE"], out, numericas=[1, 2, 3, 5], classe="compacta")


def secao_scorecard():
    hist = D["historico_logistica"]
    intercepto = COEF[0]["intercepto"] if COEF else None
    linhas_ = [(f"<code>{c['feature']}</code>", c["conjunto"], num(c["coef"], 4), num(c["erro_padrao"], 4), num(c["z"], 1),
                f"{c['p_valor']:.1e}".replace(".", ","), num(c["vif"], 2), num(c["iv"], 4), str(c["n_bins"])) for c in COEF]
    blocos = "".join(f"""<details><summary><code>{c['feature']}</code> · IV {num(c['iv'], 3)} · β {num(c['coef'], 3)}</summary><div>
{tabela_bins(c['feature'])}</div></details>""" for c in COEF)
    return f"""<p>Regressão logística (<code>statsmodels</code>, Newton) do target sobre o WoE das variáveis, ajustada nos
{num(MET[('scorecard', 'DES')]['n'])} casos de DES. Intercepto: {num(intercepto, 4)}. Coeficientes negativos são o sinal esperado
(WoE alto = mais bons = menos risco).</p>
{tabela(["Variável", "Conjunto", "β", "Erro-padrão", "z", "p-valor", "VIF", "IV", "Bins"], linhas_, numericas=[2, 3, 4, 5, 6, 7, 8], classe="compacta")}
<h3>Binning de cada variável (DES)</h3>
<p class="sub">Bins do optbinning (tendência monotônica automática, bins com ≥ 5% de DES). "nulo" é o bin dos valores ausentes; "outros",
o das categorias raras (&lt; 1%) ou não vistas em DES.</p>
{blocos}
<details><summary>Eliminação para trás ({len(hist)} passos)</summary><div>
{tabela(["Variáveis antes", "Saiu", "Motivo"], [(str(h['n_variaveis_antes']), f"<code>{h['feature']}</code>", e(h['motivo'])) for h in hist],
        numericas=[0], classe="compacta")}</div></details>"""


def secao_xgb():
    todas = D["importancia_xgb"]
    imp_d = [i for i in todas if i.get("modelo", "xgboost") == DESAFIANTE]
    imp = imp_d[:30]
    graf = barras_horizontais([i["feature"] for i in imp], [i["shap_medio_abs"] for i in imp], "Importância SHAP",
                              fmt=lambda v: num(v, 4), cor="--serie-2")
    m = MOD[DESAFIANTE]
    mono = ""
    if DESAFIANTE == "xgboost_mono":
        cont = Counter(i["monotonia"] for i in imp_d)
        ref = MOD["xgboost"]
        mono = f"""<p><strong>Monotonicidade</strong> (skill <code>data-science</code>: "boosting só com <code>monotone=</code>"): a direção de cada
variável vem da taxa de maus por bin no binning de DES — {cont.get(1, 0)} crescentes (+1), {cont.get(-1, 0)} decrescentes (−1, incluindo as
categóricas em WoE) e {cont.get(0, 0)} sem tendência (livres). Assim nenhuma variável pode inverter a relação com o risco.</p>
{tabela(["Modelo", "Alias", "Gini OOS", "Gini OOT", "KS OOT", "Estabilidade OOT"],
        [(NOME[k], f"<code>@{MOD[k]['alias']}</code>", num(gini(k, 'OOS'), 4), num(gini(k, 'OOT'), 4), num(MET[(k, 'OOT')]['ks'], 4),
          num(EST[(k, 'OOT (holdout)')]['metrica'], 4)) for k in ("xgboost_mono", "xgboost")], numericas=[2, 3, 4, 5], classe="compacta")}
<p class="sub">O XGBoost sem restrição (versão <code>{ref['versao']}</code> de <code>{ref['nome_uc']}</code>) fica registrado como referência.</p>"""
    return f"""<p>{m['n_variaveis']} variáveis (as de maior IV aprovadas até a etapa 5; numéricas com o valor original e nulos nativos,
categóricas em WoE), <code>hist</code>, hiperparâmetros por Optuna (10 tentativas) com early stopping na OOS. Desafiante: versão
<code>{m['versao']}</code> de <code>{m['nome_uc']}</code>, alias <code>@{m['alias']}</code>.</p>
{mono}
<div class="figura"><h4>{NOME[DESAFIANTE]}: as 30 variáveis com maior contribuição média (|SHAP|, amostra de 20 mil casos de DES)</h4>{graf}</div>
<details><summary>Importância de todas as variáveis ({len(imp_d)})</summary><div>
{tabela(["Feature", "Conjunto", "IV", "Monotonia", "|SHAP| médio", "Ganho total"],
        [(f"<code>{i['feature']}</code>", i["conjunto"], num(i["iv"], 4), {1: "+1", -1: "−1", 0: "livre"}.get(i.get("monotonia"), "—"),
          num(i["shap_medio_abs"], 5), compacto(i["ganho_total"])) for i in imp_d],
        numericas=[2, 4, 5], classe="compacta", busca=True, id_="tab-imp")}</div></details>"""


def secao_discriminacao():
    linhas_ = []
    for mo in MODELOS:
        for r in ("DES", "OOS", "OOT_A", "OOT_B", "OOT"):
            m = MET[(mo, r)]
            linhas_.append((NOME[mo], r, num(m["n"]), pct(m["bad_rate"], 2), num(m["auc"], 4), num(m["gini"], 4), ci(mo, r),
                            num(m["ks"], 4), ci(mo, r, "ks")))
    safras = defaultdict(dict)
    for s in D["safras"]:
        if s["recorte"] in ("OOS", "OOT_A", "OOT_B"):
            safras[s["modelo"]][s["MONTH"]] = s["gini"]
    meses = sorted({m for d_ in safras.values() for m in d_})
    g1 = linhas([str(m) for m in meses], [(NOME[mo], COR[mo], [safras[mo].get(m) for m in meses]) for mo in PRINCIPAIS],
                "Gini por safra", fmt_y=lambda v: num(v, 2), rotulo_x=lambda s: mes(int(s)),
                marcas_x={meses.index(202001): "OOT_A", meses.index(202004): "OOT_B"} if 202004 in meses else None, minimo=0.0)
    sem = defaultdict(dict)
    for s in D["semanas"]:
        if s["recorte"] == "OOT":
            sem[s["modelo"]][s["WEEK_NUM"]] = s["gini"]
    ws = sorted({w for d_ in sem.values() for w in d_})
    g2 = linhas([str(w) for w in ws], [(NOME[mo], COR[mo], [sem[mo].get(w) for w in ws]) for mo in PRINCIPAIS],
                "Gini por semana no holdout", fmt_y=lambda v: num(v, 2), rotulo_x=lambda s: s if int(s) % 4 == 0 else "", minimo=0.0)
    return f"""<p>Métricas de <code>tcc_metricas.discrimination</code> (definição do <code>credit-analytics</code>) sobre a PD
(<strong>PD maior = mais risco</strong>). IC de 95% por bootstrap com 200 reamostragens (não calculado em DES).</p>
{tabela(["Modelo", "Recorte", "Casos", "Taxa de maus", "AUC", "Gini", "IC 95% Gini", "KS", "IC 95% KS"], linhas_,
        numericas=[2, 3, 4, 5, 7], classe="compacta")}
<div class="figura"><h4>Gini por safra (OOS em 2019; holdout em 2020)</h4>
{legenda([(COR[m], NOME[m]) for m in PRINCIPAIS])}{g1}</div>
<div class="figura"><h4>Gini por semana no holdout (WEEK_NUM, só casos de 2020)</h4>
<p class="sub">É a série que entra na métrica de estabilidade da competição. Semanas com menos de 30 maus ficam de fora.</p>
{legenda([(COR[m], NOME[m]) for m in PRINCIPAIS])}{g2}</div>"""


def secao_estabilidade():
    est = [(NOME[x["modelo"]], x["recorte"], num(x["media_gini"], 4), num(x["inclinacao"], 5), num(x["dp_residuos"], 4),
            f"<strong>{num(x['metrica'], 4)}</strong>", str(x["semanas"])) for x in D["estabilidade"]]
    psis = [(NOME[p["modelo"]], p["recorte"], num(p["psi"], 4), leitura_psi(p["psi"])) for p in D["psi"]]
    csi = sorted(D["csi"], key=lambda c: -c["csi"])
    graf = barras_horizontais([f"{c['feature']} · {c['recorte']}" for c in csi[:24]], [c["csi"] for c in csi[:24]],
                              "CSI das variáveis do scorecard", fmt=lambda v: num(v, 3))
    return f"""<h3>Métrica da competição</h3>
<p><code>média(Gini semanal) + 88·min(0, inclinação) − 0,5·dp(resíduos)</code>: penaliza o modelo cujo Gini cai ao longo das semanas.</p>
{tabela(["Modelo", "Semanas de", "Gini médio", "Inclinação", "dp resíduos", "Métrica", "Semanas"], est, numericas=[2, 3, 4, 5, 6], classe="compacta")}
<h3>PSI do score (referência: DES)</h3>
<p class="sub">&lt; 0,10 estável; 0,10–0,25 atenção; &gt; 0,25 mudança de população.</p>
{tabela(["Modelo", "Recorte", "PSI", "Leitura"], psis, numericas=[2], classe="compacta")}
<h3>CSI das variáveis do scorecard</h3>
<p>Mesma fórmula do PSI, sobre a distribuição dos bins de cada variável (DES × OOT_A e DES × OOT_B). Mostra quais variáveis mudaram de
população no holdout.</p>
<div class="figura"><h4>Os 24 maiores CSI</h4>{graf}</div>
{tabela(["Variável", "Recorte", "CSI", "Leitura", "Bins"], [(f"<code>{c['feature']}</code>", c["recorte"], num(c["csi"], 4), leitura_psi(c["csi"]), str(c["bins"])) for c in csi],
        numericas=[2, 4], classe="compacta")}"""


def secao_calibracao():
    linhas_ = [(NOME[c["modelo"]], c["recorte"], pct(c["pd_media"], 2), pct(c["taxa_maus"], 2), num(c["taxa_maus"] / c["pd_media"], 3),
                num(c["slope"], 3), num(c["intercept"], 3), num(c["intercept_in_the_large"], 3), num(c["hl"], 1),
                f"{c['p_valor']:.1e}".replace(".", ",")) for c in D["calibracao"]]
    dec = defaultdict(dict)
    for x in D["calibracao_decis"]:
        dec[(x["modelo"], x["recorte"])][x["decil"]] = x
    ds = list(range(1, 11))
    graf = linhas([str(d_) for d_ in ds], [
        ("PD esperada · scorecard", "--serie-1", [dec[("scorecard", "OOT")].get(d_, {}).get("expected") for d_ in ds]),
        ("Taxa observada · OOT", "--serie-3", [dec[("scorecard", "OOT")].get(d_, {}).get("actual") for d_ in ds]),
        ("Taxa observada · DES", "--serie-2", [dec[("scorecard", "DES")].get(d_, {}).get("actual") for d_ in ds]),
    ], "Calibração por decil", fmt_y=lambda v: pct(v, 1), rotulo_x=lambda s: f"D{s}")
    return f"""<p>Slope ≈ 1 e intercept ≈ 0 (regressão do target sobre o logit da PD) indicam PD calibrada; <em>intercept in the large</em> é o
deslocamento de nível com slope fixo em 1 (positivo = o modelo subestima o risco). Com centenas de milhares de casos o Hosmer-Lemeshow
rejeita quase sempre: o tamanho do desvio está na razão observado/esperado.</p>
{tabela(["Modelo", "Recorte", "PD média", "Taxa observada", "Obs./esp.", "Slope", "Intercept", "Int. in the large", "HL", "p-valor HL"],
        linhas_, numericas=[2, 3, 4, 5, 6, 7, 8, 9], classe="compacta")}
<div class="figura"><h4>Scorecard: PD esperada × taxa observada por decil de PD (decis de DES; D10 = mais risco)</h4>
{legenda([("--serie-1", "PD esperada (OOT)"), ("--serie-3", "Observada no OOT"), ("--serie-2", "Observada em DES")])}{graf}</div>
<p class="sub">O nível do OOT depende da safra: OOT_A (jan–mar/2020) tem a taxa de maus mais alta da base e OOT_B a mais baixa. Um ajuste de
intercepto para a safra-alvo (calibração "histórico dá o formato, recente dá o nível") fica para a operação do modelo.</p>"""


def secao_faixas():
    fx = defaultdict(dict)
    for f in D["faixas"]:
        fx[f["recorte"]][f["faixa"]] = f
    letras = list("ABCDEFGHIJ")
    graf = linhas(letras, [(r, c, [fx[r].get(l, {}).get("taxa_maus") for l in letras])
                           for r, c in (("DES", "--serie-1"), ("OOT_A", "--serie-2"), ("OOT_B", "--serie-3"))],
                  "Taxa de maus por faixa", fmt_y=lambda v: pct(v, 1))
    linhas_ = []
    for l in letras:
        d_ = fx["DES"].get(l, {})
        linhas_.append((f"<strong>{l}</strong>", f"{num(d_.get('score_min'))} a {num(d_.get('score_max'))}",
                        *[pct(fx[r].get(l, {}).get("taxa_maus"), 2) for r in ("DES", "OOS", "OOT_A", "OOT_B")],
                        *[num(fx[r].get(l, {}).get("casos")) for r in ("DES", "OOT_A", "OOT_B")]))
    return f"""<p>Score de pontos do scorecard (<strong>maior = menor risco</strong>) e dez faixas pelos decis do score em DES: A = 10% de menor
risco, J = 10% de maior risco. Os cortes são fixos e aplicados a todas as partições.</p>
<div class="figura"><h4>Taxa de maus por faixa</h4>
{legenda([("--serie-1", "DES"), ("--serie-2", "OOT_A"), ("--serie-3", "OOT_B")])}{graf}</div>
{tabela(["Faixa", "Score (DES)", "Maus DES", "OOS", "OOT_A", "OOT_B", "Casos DES", "OOT_A", "OOT_B"], linhas_,
        numericas=[2, 3, 4, 5, 6, 7, 8], classe="compacta")}
<p class="sub">Score de {num(D['base']['score_min'])} a {num(D['base']['score_max'])} pontos em toda a base.</p>"""


def secao_checagens():
    return tabela(["Modelo", "Checagem", "Valor", "Resultado"],
                  [(NOME.get(c["modelo"], c["modelo"]), f"<code>{c['checagem']}</code>",
                    num(c["valor"], 4) if c["valor"] is not None else "—", "ok" if c["ok"] else "<strong>falha</strong>")
                   for c in D["checagens"]], numericas=[2], classe="compacta") + """
<p class="sub">Limites da skill <code>data-science</code>. "gap de Gini OOS − OOT &lt; 0,05" testa se o modelo perde poder fora do tempo;
"Hosmer-Lemeshow p &gt; 0,05" quase sempre falha com amostras grandes e é lido junto com a tabela de calibração.</p>"""


def secao_registro():
    return tabela(["Modelo", "Nome no Unity Catalog", "Versão", "Alias", "Variáveis", "AUC DES", "AUC OOS", "AUC OOT", "Run MLflow"],
                  [(NOME[m["modelo"]], f"<code>{m['nome_uc']}</code>", m["versao"], f"<code>@{m['alias']}</code>", str(m["n_variaveis"]),
                    num(m["auc_des"], 4), num(m["auc_oos"], 4), num(m["auc_oot"], 4), f"<code>{m['run_id'][:12]}…</code>")
                   for m in D["modelos"]], numericas=[4, 5, 6, 7], classe="compacta") + f"""
<p>Experimento MLflow: <code>{D['modelos'][0]['experimento']}</code>. O scorecard é um modelo <em>pyfunc</em> que recebe os valores originais,
aplica os bins e o WoE e devolve a PD; antes do registro, o notebook confere que ele reproduz o escore calculado no Spark (diferença máxima
&lt; 1e-9). Uso: <code>mlflow.pyfunc.load_model("models:/workspace.tcc_ml.pd_scorecard@champion")</code>.</p>"""

SEXO, IDADE = "pe__sex_738L", "pe__birth_259D__dias_desde"


def _bins(feature):
    """Bins do binning ótimo (DES) com casos, maus, taxa de maus e WoE, sem as linhas vazias de nulo/outros."""
    r = REGRAS[feature]
    cont = [c for c in json.loads(r["contagens"]) if sum(c)]
    woe = json.loads(r["woe"])
    rot = json.loads(r["splits"])
    if r["tipo"] == "numerica":   # dias desde o nascimento -> anos
        anos = [x / 365.25 for x in rot]
        rot = ([f"até {num(anos[0], 1)}"] + [f"{num(a, 1)} a {num(b, 1)}" for a, b in zip(anos, anos[1:])]
               + [f"mais de {num(anos[-1], 1)}"])
    else:
        rot = [", ".join(g) for g in rot]
    return [(rot[i], bons + maus, maus, maus / (bons + maus), woe[i]) for i, (bons, maus) in enumerate(cont)]


def _posicao(feature):
    """Posição da variável na importância de cada boosting (None = fora das 150 candidatas)."""
    pos = {}
    for chave, imp in (("importancia_xgb", "shap_medio_abs"), ("importancia_adicionais", "importancia")):
        por_mod = defaultdict(list)
        for x in D.get(chave, []):
            por_mod[x["modelo"]].append(x)
        for m, xs in por_mod.items():
            xs.sort(key=lambda x: -(x[imp] or 0))
            pos[m] = next((i + 1 for i, x in enumerate(xs) if x["feature"] == feature), None)
    return pos


def secao_sensiveis():
    if SEXO not in REGRAS or IDADE not in REGRAS:
        return ""
    coef = {c["feature"]: c for c in COEF}
    pos_sexo, pos_idade = _posicao(SEXO), _posicao(IDADE)
    boost = [m for m in MODELOS if m != "scorecard"]
    b_sexo, b_idade = _bins(SEXO), _bins(IDADE)
    cab = ["Bin", "Casos (DES)", "Maus", "Taxa de maus", "WoE"]

    def linhas_bins(bins):
        return [(e(r), num(n), num(mau), pct(t, 2), num(w, 3)) for r, n, mau, t, w in bins]

    def no_sc(f):
        if f not in coef:
            return "fora do scorecard"
        c = coef[f]
        return f"no scorecard (β = {num(c['coef'], 3)}, p = {num(c['p_valor'], 4)}, VIF {num(c['vif'], 2)})"

    def pos_txt(pos):
        return "; ".join(f"{NOME[m]}: {('#' + str(pos[m]) + ' de 150') if pos.get(m) else 'não usa'}" for m in boost if m in pos)

    min_reajuste = DUR.get("binning_selecao", 0) + DUR.get("modelos", 0) + DUR.get("avaliacao", 0)
    return f"""<p>Duas variáveis do scorecard descrevem a pessoa, e não o comportamento de crédito: sexo e idade. A decisão sobre elas é de
política, não só estatística, e fica registrada aqui com os números que a sustentam.</p>
{tabela(["Variável", "IV (DES)", "PSI 2019-S1 × S2", "Scorecard", "Posição na importância dos boostings"], [
        (f"<code>{SEXO}</code> (sexo)", num(REGRAS[SEXO]['iv'], 3), num(REGRAS[SEXO]['psi_s1_s2'], 4), no_sc(SEXO), pos_txt(pos_sexo)),
        (f"<code>{IDADE}</code> (idade)", num(REGRAS[IDADE]['iv'], 3), num(REGRAS[IDADE]['psi_s1_s2'], 4), no_sc(IDADE), pos_txt(pos_idade)),
    ], numericas=[1, 2])}
<h3>Sexo: bins em DES</h3>
{tabela(cab, linhas_bins(b_sexo), numericas=[1, 2, 3, 4], classe="compacta")}
<h3>Idade (anos): bins em DES</h3>
{tabela(cab, linhas_bins(b_idade), numericas=[1, 2, 3, 4], classe="compacta")}
<h3>Sexo: problema e decisão</h3>
<ul>
<li><strong>Por que é um problema.</strong> Sexo não causa risco: carrega diferenças de renda, ocupação e produto. Usá-lo dá escores
diferentes a duas pessoas com o mesmo perfil financeiro só pelo sexo — discriminação direta, mesmo quando, como aqui, favorece as
mulheres (taxa de maus {pct(b_sexo[0][3], 1)} em {e(b_sexo[0][0])} contra {pct(b_sexo[1][3], 1)} em {e(b_sexo[1][0])}). A Lei do Cadastro Positivo
(Lei 12.414/2011, art. 3º, §3º) proíbe anotar informações sensíveis, entre elas o sexo, em bancos de dados de crédito; a LGPD tem o
princípio da não discriminação (art. 6º, IX) e o direito de revisão de decisões automatizadas (art. 20); nos EUA a ECOA proíbe o uso de
sexo, e o AI Act europeu classifica o scoring de crédito como alto risco.</li>
<li><strong>Onde ela está.</strong> Só no scorecard. Os boostings usam as 150 variáveis de maior IV aprovadas até a etapa 5, e o sexo
(IV {num(REGRAS[SEXO]['iv'], 3)}) fica fora desse corte: nenhum dos {len(boost)} modelos de boosting/EBM a usa.</li>
<li><strong>Decisão (16/10/2026): mantida por ora.</strong> O TCC compara metodologias sobre a base pública do Kaggle; a variável fica
visível e documentada em vez de removida em silêncio. Para uso real, ou para o texto final, o recomendado é reajustar sem ela e reportar
a diferença de Gini no holdout.</li>
<li><strong>Custo do reajuste.</strong> Como só o scorecard muda: excluir a variável por política no funil (<code>tcc_config.py</code>),
rodar <code>08_binning_selecao</code> → <code>09_modelos</code> → <code>10_avaliacao</code> (≈ {num(min_reajuste, 0)} min no serverless pelos
tempos medidos) e documentar — cerca de 1h30 no total. Os boostings saem iguais (mesmas 150 variáveis, mesmas sementes) e os modelos
adicionais não precisam rodar de novo. A eliminação para trás pode trocar outra variável além do sexo; com IV de
{num(REGRAS[SEXO]['iv'], 3)}, a queda esperada de Gini é pequena, mas só a execução mede.</li>
</ul>
<h3>Idade: por que fica</h3>
<ul>
<li>O risco cai de forma monotônica com a idade (taxa de maus de {pct(b_idade[0][3], 1)} no bin mais jovem a {pct(b_idade[-1][3], 1)}
no mais velho), com leitura econômica: estabilidade, tempo de histórico, fase da carreira. É variável usual em scorecards e está entre
as seis mais importantes de todos os boostings.</li>
<li>O cuidado legal é com idosos: o Estatuto da Pessoa Idosa (Lei 10.741/2003, art. 96) pune dificultar o acesso a operações bancárias
por causa da idade. Aqui a idade alta <strong>melhora</strong> o escore (WoE {num(b_idade[-1][4], 3)} no último bin), e a restrição
monotônica dos boostings mantém esse sentido: a variável não penaliza idosos.</li>
<li>Os jovens são penalizados (WoE {num(b_idade[0][4], 3)} no primeiro bin): reflete histórico curto e risco observado, e fica
declarado como limitação.</li>
</ul>"""


def secao_limitacoes():
    sensiveis = [c for c in COEF if "sex" in c["feature"].lower() or "gender" in c["feature"].lower()]
    alerta = ""
    if sensiveis:
        alerta = ("<div class='caixa'><p><strong>Variável sensível no scorecard.</strong> "
                  + ", ".join(f"<code>{c['feature']}</code> (β = {num(c['coef'], 3)}, IV {num(c['iv'], 3)})" for c in sensiveis)
                  + " entrou pelo critério estatístico e foi mantida por decisão explícita; análise, base legal e custo do reajuste"
                  " na seção de variáveis sensíveis.</p></div>")
    return alerta + """<ul>
<li><strong>Nível da PD por safra</strong>: o modelo é calibrado em 2019; o OOT_A tem taxa de maus mais alta e o OOT_B mais baixa. A
ordenação (Gini) é o que se compara entre períodos; o nível pede recalibração periódica.</li>
<li><strong>Fontes que mudam no tempo</strong>: registros fiscais e detalhes de pessoa mudam de cobertura em 2020 (ver CSI); o funil
só olha 2019 para não usar o holdout.</li>
<li><strong>Boostings</strong>: tuning e early stopping na OOS (declarado); a comparação justa é no OOT. O XGBoost sem restrição não tem
monotonicidade (é a referência); o desafiante e o LightGBM têm.</li>
<li><strong>Jovens</strong> recebem escore pior pela idade (risco observado, histórico curto); declarado na seção de variáveis sensíveis.</li>
<li><strong>Deslocamento de até 14 dias</strong> entre datas da base e a decisão (Fase 1): o corte estrito pode descartar eventos que,
na realidade, eram anteriores à decisão — escolha conservadora.</li>
</ul>"""


def secao_reproduzir():
    return """<pre><code>databricks bundle deploy -t dev -p DEFAULT
databricks bundle run tcc_v2_fase3 -t dev -p DEFAULT          # binning + modelos + avaliação
databricks bundle run tcc_v2_ponta_a_ponta -t dev -p DEFAULT   # Fase 1 -> 2 -> 3 a partir do parquet

py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase3.py
py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase3.py
py -3.12 tests/test_tcc_metricas.py                           # métricas contra o sklearn</code></pre>"""


YGG_ARQ = PASTA / "verificacao_yggdrasil.json"


def secao_comparacao():
    if len(MODELOS) <= 3 and not D.get("comparacao"):
        return ""
    cmp_ = {(c["modelo"], c["recorte"]): c for c in D.get("comparacao", [])}

    def dif(m):
        c = cmp_.get((m, "OOT"))
        if not c:
            return "—"
        sinal = "+" if c["dif_gini"] >= 0 else ""
        return (f"{sinal}{num(c['dif_gini'], 4)} [{num(c['dif_inf'], 4)}; {num(c['dif_sup'], 4)}]"
                + (" <strong>*</strong>" if c["significativa"] else ""))

    linhas_ = [(NOME[m], f"<code>@{MOD[m]['alias']}</code>", num(gini(m, 'OOS'), 4), num(gini(m, 'OOT_A'), 4), num(gini(m, 'OOT_B'), 4),
                f"<strong>{num(gini(m, 'OOT'), 4)}</strong>", num(MET[(m, 'OOT')]['ks'], 4),
                num(EST[(m, 'OOT (holdout)')]['metrica'], 4) if (m, 'OOT (holdout)') in EST else "—", dif(m)) for m in MODELOS]
    # importância por modelo adicional: uma linha por variável, colunas por modelo (ordem pelo primeiro modelo presente)
    por_mod = {}
    for i in D.get("importancia_adicionais", []):
        por_mod.setdefault(i["modelo"], {})[i["feature"]] = i
    mods_imp = [m for m in ("catboost", "lightgbm_mono", "ebm") if m in por_mod]
    ref = mods_imp[0] if mods_imp else None
    top = sorted(por_mod.get(ref, {}).values(), key=lambda i: -(i["importancia"] or 0))[:15] if ref else []
    tab_imp = ""
    if top:
        tab_imp = (f"<h3>Importância nos modelos adicionais (15 maiores pelo {NOME[ref]})</h3>"
                   + tabela(["Feature", "Conjunto", "IV"] + [NOME[m] for m in mods_imp],
                            [(f"<code>{i['feature']}</code>", i["conjunto"], num(i["iv"], 4),
                              *[num(por_mod[m].get(i["feature"], {}).get("importancia"), 4) for m in mods_imp]) for i in top],
                            numericas=list(range(2, 3 + len(mods_imp))), classe="compacta")
                   + "<p class='sub'>|SHAP| médio no LightGBM e no CatBoost; importância média absoluta dos termos no EBM.</p>")
    # leitura gerada dos números (nada escrito à mão que possa ficar desatualizado)
    outros = [m for m in MODELOS if m != "scorecard" and (m, "OOT") in cmp_]
    ordem = sorted(MODELOS, key=lambda m: -gini(m, "OOT"))
    acima = [m for m in outros if cmp_[(m, "OOT")]["significativa"] and cmp_[(m, "OOT")]["dif_gini"] > 0]
    abaixo = [m for m in outros if cmp_[(m, "OOT")]["significativa"] and cmp_[(m, "OOT")]["dif_gini"] < 0]
    paradoxo = [m for m in abaixo if all((m, r) in cmp_ and cmp_[(m, r)]["dif_gini"] > 0 for r in ("OOT_A", "OOT_B"))]
    nomes = lambda ms: ", ".join(NOME[m] for m in ms) or "nenhum"  # noqa: E731
    leitura = ("<p><strong>Leitura.</strong> Ordem pelo Gini no OOT: "
               + " &gt; ".join(f"{NOME[m]} ({num(gini(m, 'OOT'), 3)})" for m in ordem) + ". "
               + f"Superam o scorecard com diferença demonstrada: {nomes(acima)}; ficam abaixo: {nomes(abaixo)}.")
    for m in paradoxo:
        c = CAL.get((m, "OOT_A")), CAL.get((m, "OOT_B"))
        leitura += (f" O {NOME[m]} ganha do scorecard em OOT_A ({num(cmp_[(m, 'OOT_A')]['dif_gini'], 3)}) e em OOT_B "
                    f"({num(cmp_[(m, 'OOT_B')]['dif_gini'], 3)}), mas perde no OOT agregado: o Gini do conjunto mistura os dois períodos, e a PD "
                    f"média do modelo quase não muda entre eles ({pct(c[0]['pd_media'], 1)} → {pct(c[1]['pd_media'], 1)}) enquanto a taxa de maus "
                    f"cai de {pct(c[0]['taxa_maus'], 1)} para {pct(c[1]['taxa_maus'], 1)}. Ordenar bem dentro de cada período não basta "
                    "quando o nível do escore não acompanha a mudança de período." if all(c) else "")
    leitura += ("</p><p>Nenhum dos adicionais passa o XGBoost monotônico de forma relevante: o LightGBM monotônico chega ao mesmo Gini "
                f"({num(gini('lightgbm_mono', 'OOT'), 3)} contra {num(gini('xgboost_mono', 'OOT'), 3)}), o que confirma que o teto da base, com "
                "estas variáveis e monotonicidade, está perto de 0,62 no holdout. O ganho dos boostings que superam o scorecard (de "
                + " a ".join(num(f(cmp_[(m, "OOT")]["dif_gini"] for m in acima), 3) for f in (min, max))
                + " de Gini) é pequeno diante do custo de explicar 150 variáveis.</p>"
                if {"lightgbm_mono", "xgboost_mono"} <= set(MODELOS)
                and max(gini(m, "OOT") for m in ("lightgbm_mono", "catboost", "ebm") if m in MOD) - gini("xgboost_mono", "OOT") < 0.005
                else "</p>")
    return f"""<p>Todos os modelos estimados nas mesmas condições (mesmas variáveis, ajuste em DES, tuning na OOS, holdout intocado) e
avaliados com as mesmas métricas. A última coluna é a diferença de Gini contra o scorecard no OOT, com IC de 95% por bootstrap
<strong>pareado</strong> (os dois modelos avaliados nos mesmos casos reamostrados); <strong>*</strong> = diferença demonstrada.</p>
{tabela(["Modelo", "Alias", "Gini OOS", "Gini OOT_A", "Gini OOT_B", "Gini OOT", "KS OOT", "Estabilidade OOT", "Δ Gini vs scorecard (OOT)"],
        linhas_, numericas=[2, 3, 4, 5, 6, 7], classe="compacta")}
<p class="sub"><strong>LightGBM</strong>: mesmas restrições monotônicas do XGBoost monotônico, Optuna com 10 tentativas;
<strong>CatBoost</strong>: categóricas cruas com <em>ordered target statistics</em>, parâmetros fixos da melhor de duas tentativas (cada tentativa
levava de 22 a 55 min no CPU do serverless e as duas deram a mesma AUC na OOS); <strong>EBM</strong>: modelo aditivo puro (uma curva por
variável, sem interações), ajustado numa amostra de 200 mil casos de DES.</p>
{leitura}
{tab_imp}"""


def secao_yggdrasil():
    if not YGG_ARQ.exists():
        return "<p>Verificação ainda não executada.</p>"
    y = json.loads(YGG_ARQ.read_text(encoding="utf-8"))
    am = y["amostras"]
    hold = tabela(["Modelo", "AUC", "IC 95% AUC", "Gini", "KS", "IC 95% KS"],
                  [(e(h["modelo"]), num(h["auc"], 4), f"[{num(h['auc_ic'][0], 4)}; {num(h['auc_ic'][1], 4)}]", num(h["gini"], 4),
                    num(h["ks"], 4), f"[{num(h['ks_ic'][0], 4)}; {num(h['ks_ic'][1], 4)}]") for h in y["holdout"]],
                  numericas=[1, 3, 4], classe="compacta")
    funil_y = tabela(["Etapa", "Entrada", "Excluídas", "Saída"],
                     [(f["etapa"], num(f["n_entrada"]), num(f["n_excluidas"]), num(f["n_saida"])) for f in y["selecao_funil"]],
                     numericas=[1, 2, 3], classe="compacta")
    chk = y["checagens_skill"]
    pp = y["data_profiler"]["resumo"]
    descartar_nulos = sum(1 for r in pp if (r.get("motivo_recomendacao") or "").startswith("nao eleita no profiling: nulos"))
    vaz = [r["variavel"] for r in pp if r.get("suspeita_vazamento")]
    return f"""<p>Verificação cruzada com o <strong>motor da skill <code>data-science</code></strong> — Yggdrasil {y['yggdrasil']} num ambiente local com as
restrições da skill (<code>scikit-learn&lt;1.8</code>, <code>pandas&lt;3</code>, <code>mlflow&lt;3</code>) — e com a triagem da skill
<code>data-profiler</code>. Amostra determinística por hash do <code>case_id</code>: {num(am['DES'])} casos de DES, {num(am['OOT'])} da OOS
(validação, o "OOT" da skill) e {num(am['HOLDOUT'])} do holdout de 2020, com as {y['n_features_candidatas']} variáveis aprovadas até a etapa 5.
O holdout ficou fora do <code>ModelSegmenter</code> e só foi pontuado no fim, como a skill manda.</p>
<h3>Holdout: Yggdrasil × Fase 3 nas mesmas linhas</h3>{hold}
<div class="caixa ok"><p>Os dois motores chegam ao mesmo patamar: o scorecard WoE do Yggdrasil (seleção própria, {len(y['selecionadas_scorecard'])} variáveis,
ajustado em 15% de DES) e o da Fase 3 (25 variáveis, DES inteiro) têm ICs de AUC sobrepostos; os XGBoost monotônicos praticamente coincidem.
O Hosmer-Lemeshow também rejeita no Yggdrasil (p = {y['hosmer_lemeshow_scorecard']['p_value']:.1e}): efeito do tamanho da amostra.</p></div>
<h3>Seleção do Yggdrasil (<code>select_features</code>)</h3>{funil_y}
<h3>Triagem do <code>data_profiler</code></h3>
<p>{descartar_nulos} das {len(pp)} variáveis mais fortes recebem "Descartar" por <em>nulos &gt; 5%</em> — o critério de elegibilidade herdado da V1.
Aqui ele é conservador demais: o nulo carrega informação (o próprio profiler mede <code>poder_do_nulo</code>), e o binning trata o nulo como faixa
própria. Suspeita de vazamento sinalizada: {len(vaz)} variáveis{(' (' + ', '.join(f'<code>{v}</code>' for v in vaz[:8]) + ')') if vaz else ''} — o padrão
<code>over</code> do profiler casa com <em>overdue</em> (atraso <strong>passado</strong>), que é legítimo.</p>
<h3>Checagens da skill no holdout</h3>
{tabela(["Checagem", "Resultado"], [(f"<code>{k}</code>", "ok" if v else "<strong>falha</strong>") for k, v in chk.items()], classe="compacta")}
<p class="sub">Ambiente: venv <code>~/.claude-local/venvs/data-science</code> (Python 3.13). Achado: o <code>data_profiler</code> não funciona com
Polars 2 (<code>cast(Date)</code> de texto foi removido); foi preciso fixar <code>polars&lt;2</code>, que vale incluir no <code>restricoes.txt</code>
da skill. Script: <code>Projeto_V2/yggdrasil/verificacao.py</code>; tempo: {num(y['minutos'], 1)} min.</p>"""


def gerar_relatorio():
    blocos = [
        ("resumo", "Resumo", secao_resumo()),
        ("feito", "O que foi feito", secao_feito()),
        ("funil", "Funil de seleção (DES)", secao_funil()),
        ("scorecard", "Scorecard: coeficientes e binning", secao_scorecard()),
        ("xgb", "XGBoost desafiante", secao_xgb()),
        ("comparacao", "Comparação de todos os modelos", secao_comparacao()),
        ("discriminacao", "Discriminação por partição, safra e semana", secao_discriminacao()),
        ("estabilidade", "Estabilidade: métrica da competição, PSI e CSI", secao_estabilidade()),
        ("calibracao", "Calibração", secao_calibracao()),
        ("faixas", "Escala de score e faixas de risco", secao_faixas()),
        ("checagens", "Checagens", secao_checagens()),
        ("yggdrasil", "Verificação cruzada com a skill data-science (Yggdrasil)", secao_yggdrasil()),
        ("registro", "MLflow e Unity Catalog", secao_registro()),
        ("sensiveis", "Variáveis sensíveis: sexo e idade", secao_sensiveis()),
        ("limitacoes", "Limitações", secao_limitacoes()),
        ("reproduzir", "Como reproduzir", secao_reproduzir()),
    ]
    secoes = [(i, f"{n}. {t}", h) for n, (i, t, h) in enumerate([b for b in blocos if b[2]], start=1)]
    sub = (f"TCC V2 — scorecard WoE (champion), XGBoost monotônico (challenger) e {len(MODELOS) - 2} modelos de comparação, "
           f"avaliados no holdout de 2020. Dados extraídos em "
           f"{D['gerado_em'][:10]}; Job executado em {EXEC['inicio'][:10]}"
           + (f" e {EXEC_ADIC['inicio'][:10]}." if EXEC_ADIC is not EXEC and EXEC_ADIC['inicio'][:10] != EXEC['inicio'][:10] else "."))
    (PASTA / "fase3_relatorio.html").write_text(pagina("Relatório da Fase 3: modelagem e avaliação", sub, secoes), encoding="utf-8")


def gerar_grafo():
    t = DUR
    cont = Counter(f["etapa_saida"] or "aprovada" for f in FUNIL)
    base = No("base", "tcc_gold.base_features", [f"{num(len(FUNIL))} features", "partição DES/OOS/OOT"], "gold", "<p>Saída da Fase 2.</p>")
    metr = No("metr", "tcc_metricas.py", ["definições credit-analytics", "testado contra sklearn"], "config",
              "<p>AUC Mann-Whitney, Gini, KS, PSI por decis, calibração, bootstrap, HL, métrica da competição, escala de pontos.</p>")
    rev = No("rev", "Revisão (agente revisor)", ["6 apontamentos corrigidos"], "config", "<p>Revisão de correção com contexto limpo, antes de executar.</p>")
    t1 = No("t1", "08_binning_selecao", [f"etapas 1–5 · {num(t.get('binning_selecao'), 1)} min"], "task",
            "<p>Cobertura, estabilidade 2019-S1×S2, IV por decis (Spark); optbinning nas 250 melhores; PSI dentro de DES; WoE de todas as partições.</p>")
    t2 = No("t2", "09_modelos", [f"etapas 6–7 + XGBoost · {num(t.get('modelos'), 1)} min"], "task",
            "<p>Correlação de WoE, logística com eliminação para trás, XGBoost com Optuna, MLflow, registro no UC, escores.</p>")
    t3 = No("t3", "10_avaliacao", [f"métricas e checagens · {num(t.get('avaliacao'), 1)} min"], "task",
            "<p>Discriminação com IC, estabilidade, PSI/CSI, calibração, escala de score e faixas, checagens da skill.</p>")
    adic = [m for m in ("lightgbm_mono", "catboost", "ebm") if m in MOD]
    t4 = No("t4", "11_modelos_adicionais", [f"for_each: {len(adic)} modelos · {num(t.get('modelos_adicionais'), 1)} min"], "task",
            "<p>Uma iteração por modelo (LightGBM monotônico, CatBoost, EBM), uma de cada vez; cada uma grava suas tabelas, "
            "então um modelo lento não derruba os outros.</p>")
    t5 = No("t5", "12_juntar_adicionais", [f"run_if ALL_DONE · {num(t.get('juntar_adicionais'), 1)} min"], "task",
            "<p>Junta as PDs dos adicionais em dados_com_score e consolida a importância das variáveis.</p>")
    regras = No("regras", "tcc_ml.binning_regras", [f"{len(D['regras'])} variáveis binadas"], "relatorio", "<p>Bins, WoE, contagens, IV, PSI.</p>")
    funil = No("funil", "tcc_ml.funil_selecao", [f"{cont.get('no_scorecard', 0)} no scorecard"], "relatorio", "<p>Etapa e motivo de saída de cada variável.</p>")
    woe = No("woe", "tcc_gold.base_woe", ["WoE das aprovadas"], "gold", "<p>WoE aplicado em Spark, todas as partições.</p>")
    sc = No("sc", "pd_scorecard @champion", [f"{len(VARS)} variáveis · v{MOD['scorecard']['versao']}"], "resultado",
            "<p>Modelo pyfunc registrado no Unity Catalog.</p>")
    xg = No("xg", f"{MOD[DESAFIANTE]['nome_uc'].split('.')[-1]} @challenger",
            [f"{MOD[DESAFIANTE]['n_variaveis']} variáveis · v{MOD[DESAFIANTE]['versao']}"], "resultado",
            f"<p>{NOME[DESAFIANTE]} registrado no Unity Catalog.</p>")
    cand = [No(f"c_{m}", f"pd_{m} @{MOD[m]['alias']}", [f"{MOD[m]['n_variaveis']} variáveis · v{MOD[m]['versao']}"], "resultado",
               f"<p>{NOME[m]}: Gini OOT {num(gini(m, 'OOT'), 3)}.</p>") for m in MODELOS if m not in ("scorecard", DESAFIANTE)]
    score = No("score", "tcc_gold.dados_com_score", [f"PD dos {len(MODELOS)} modelos", "score e faixa A–J"], "gold", "<p>Todos os 1.526.659 casos.</p>")
    rel = No("rel", "tcc_relatorios (13 tabelas)", ["métricas, PSI/CSI,", "calibração, faixas, checagens"], "relatorio", "<p>Base deste relatório.</p>")
    r1 = No("r1", "Gini no holdout", [f"{NOME[m].split(' (')[0]} {num(gini(m, 'OOT'), 3)}" for m in sorted(MODELOS, key=lambda m: -gini(m, 'OOT'))],
            "resultado", "<p>" + "; ".join(f"{NOME[k]}: OOT_A {num(gini(k, 'OOT_A'), 3)}, OOT_B {num(gini(k, 'OOT_B'), 3)}" for k in MODELOS) + ".</p>")
    falhas = [c for c in D["checagens"] if not c["ok"]]
    r2 = No("r2", "Checagens", [f"{len(D['checagens']) - len(falhas)}/{len(D['checagens'])} passaram"], "alerta" if falhas else "resultado",
            "<p>" + (", ".join(f"{c['modelo']}.{c['checagem']}" for c in falhas) or "Todas passaram.") + "</p>")
    colunas = [
        ("Entradas", [base, metr, rev]),
        ("Job tcc_v2_fase3", [t1, t2] + ([t4, t5] if adic else []) + [t3]),
        ("Tabelas e modelos", [regras, funil, woe, Grupo("uc", "Unity Catalog · modelos", [sc, xg] + cand, "gold", "<p>MLflow + UC.</p>"), score, rel]),
        ("Resultados", [r1, r2]),
    ]
    arestas = [
        *([Aresta("t2", "t4", "dep"), Aresta("t4", "t5", "dep"), Aresta("t5", "t3", "dep"), Aresta("t4", "uc", rotulo="@candidato"),
           Aresta("t5", "score")] if adic else [Aresta("t2", "t3", "dep")]),
        Aresta("t1", "t2", "dep"),
        Aresta("base", "t1", rotulo="DES"), Aresta("rev", "t1"), Aresta("metr", "t3"),
        Aresta("t1", "regras"), Aresta("t1", "funil"), Aresta("t1", "woe"),
        Aresta("woe", "t2"), Aresta("regras", "t2"), Aresta("t2", "uc", rotulo="registra"), Aresta("t2", "score"),
        Aresta("score", "t3"), Aresta("t3", "rel"), Aresta("rel", "r1"), Aresta("rel", "r2"),
    ]
    g = Grafo("Fase 3 — modelagem e avaliação",
              f"Funil em DES → scorecard WoE ({len(VARS)} variáveis, champion), {NOME[DESAFIANTE]} (challenger) e "
              f"{len(MODELOS) - 2} modelos de comparação → avaliação no holdout de 2020. Job serverless de {num(TEMPO_JOB, 1)} min.", colunas, arestas,
              rodape=f"Números das execuções {EXEC['run_id']} ({EXEC['inicio'][:10]})"
                     + (f" e {EXEC_ADIC['run_id']} ({EXEC_ADIC['inicio'][:10]})" if EXEC_ADIC is not EXEC else "") + ". Relatório: fase3_relatorio.html.")
    g.html(PASTA / "fase3_grafo.html")
    g.excalidraw(PASTA / "fase3_grafo.excalidraw")


if __name__ == "__main__":
    gerar_relatorio()
    gerar_grafo()
    for nome in ("fase3_relatorio.html", "fase3_grafo.html", "fase3_grafo.excalidraw"):
        print(f"{nome}: {(PASTA / nome).stat().st_size / 1024:.0f} KB")
