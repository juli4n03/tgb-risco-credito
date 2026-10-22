"""
Documentação das fases 3.1, 3.2 e 3.3 da V3 e o relatório final V1 × V2 × V3, só a partir dos JSONs gravados pelos notebooks:

    fase_3_1/triagem.json (+ perfil_dados.md do agente dados) · fase_3_2/resultados.json · fase_3_3/economia.json
    fase_3_4/revisao.json (vereditos do agente revisor, gravado à mão a partir da saída do agente)

Para cada fase: <fase>_relatorio.html, <fase>_grafo.html, <fase>_grafo.excalidraw. Final: fase_3_4/v3_relatorio_final.html.

    py -3.13 v3/documentacao/_gerador/gerar_v3.py
"""

import json
import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V3.parent / "v2" / "Projeto_V2" / "documentacao" / "_gerador"))
from grafo import Aresta, Grafo, Grupo, No  # noqa: E402
from relatorio import barras_horizontais, cartoes, e, linhas, num, pagina, pct, tabela  # noqa: E402

DOC = V3 / "documentacao"
TRI = json.loads((DOC / "fase_3_1" / "triagem.json").read_text(encoding="utf-8"))
RES = json.loads((DOC / "fase_3_2" / "resultados.json").read_text(encoding="utf-8"))
ECO = json.loads((DOC / "fase_3_3" / "economia.json").read_text(encoding="utf-8"))
REV_ARQ = DOC / "fase_3_4" / "revisao.json"
REV = json.loads(REV_ARQ.read_text(encoding="utf-8")) if REV_ARQ.exists() else None
V3_NOME = "V3 · scorecard WoE (Yggdrasil)"
HOLD = {h["modelo"]: h for h in RES["holdout"]}
CMP = {c["contra"]: c for c in RES["comparacao_v2"]}


def leitura(contra):
    """'ganha de' / 'perde para' / 'empata com', pelo IC pareado da diferença V3 − modelo."""
    c = CMP[contra]
    return "empata com" if not c["significativa"] else ("ganha de" if c["dif_gini"] > 0 else "perde para")


def ic(contra):
    c = CMP[contra]
    return f"{num(c['dif_gini'], 4)} [{num(c['dif_inf'], 4)}; {num(c['dif_sup'], 4)}]"


def mil(v):
    return num(v / 1e6, 0) + " mi"


def salvar(pasta, nome, titulo, subtitulo, secoes):
    (DOC / pasta).mkdir(parents=True, exist_ok=True)
    secoes = [(i, f"{n}. {t}", h) for n, (i, t, h) in enumerate([s for s in secoes if s[2]], start=1)]
    (DOC / pasta / nome).write_text(pagina(titulo, subtitulo, secoes), encoding="utf-8")


# ============================================================================ 3.1
def rel_3_1():
    rec = {r["recomendacao"]: r["len"] for r in TRI["recomendacao"]}
    elei = TRI["eleicao"]
    eleitas = sum(x["qtd"] for x in elei if x["variavel_eleita"] == "Eleita")
    red = TRI["redundancia"]
    susp = TRI["suspeitas"]
    resumo = cartoes([
        ("Features avaliadas", num(TRI["n_features"]), "1.217 point-in-time + 15 flags"),
        ("Eleitas no profile", num(eleitas), "cobertura ≥ 5%, sem quase-constante"),
        ("Candidatas finais", num(TRI["candidatas_finais"]), f"de {TRI['candidatas_iniciais']} após redundância"),
        ("Tempo", f"{num(TRI['minutos_total'], 1)} min", "Polars local, lotes de 100"),
    ]) + f"""<p>A triagem da skill <code>data-profiler</code> rodou na base inteira de 2019 — DES ({num(TRI['particoes'][0]['casos'])} casos) como
referência e OOS como validação. O holdout de 2020 foi exportado junto, mas não entrou em nenhuma decisão.</p>
<ul>
<li><strong>Do Spark para o Polars.</strong> O backend Spark do pacote monta, na primeira etapa do <code>profile</code>, uma única agregação com 16
estatísticas por coluna numérica (≈ 17.600 expressões, ~1.100 <code>percentile_approx</code>) — o parâmetro de lote não vale para essa etapa.
No compute do Free Edition a consulta passou de 95 min sem terminar e o run foi cancelado. Em Polars, em lotes de 100 colunas, a triagem
inteira levou {num(TRI['tempos']['triagem_min'], 1)} min (resultado idêntico: as estatísticas de uma variável não dependem das outras).
<em>Sugestão para o kit:</em> aplicar <code>spark_lote_variaveis</code> também em <code>estatisticas_numericas</code>.</li>
<li><strong>Vazamento:</strong> {len(susp)} variáveis marcadas pelo nome (atraso, <code>overdue</code>, <code>dpd</code>) — todas liberadas pela evidência
dos dados: IV máximo {num(max(s['iv'] for s in susp), 3)} (limite 0,5), AUC máxima {num(max(max(s['auc_bruto'] or 0, s['auc_woe'] or 0) for s in susp), 3)}
(limite 0,85) e as {TRI['dias_desde']['colunas']} variáveis "dias desde" com mínimo {TRI['dias_desde']['minimo_geral']} (nenhum evento na decisão ou depois).</li>
<li><strong>Redundância:</strong> {red['pares_altos']} pares acima dos limites (|ρ| &gt; 0,70 ou V &gt; 0,50) entre as {red['avaliadas']} candidatas; {red['removidas']}
saíram, ficando sempre a de maior IV.</li>
</ul>"""
    eleicao = tabela(["Tipo", "Status", "Motivo", "Variáveis"],
                     [(e(x["tipo"]), e(x["variavel_eleita"]), e(x["motivo"] or "—"), num(x["qtd"])) for x in elei], numericas=[3])
    recomendacao = tabela(["Recomendação do pacote", "Variáveis"], [(e(r["recomendacao"]), num(r["len"])) for r in TRI["recomendacao"]], numericas=[1])
    classes = tabela(["Classe de IV", "Variáveis"], [(e(r["classificacao_iv"]), num(r["len"])) for r in TRI["classificacao_iv"]], numericas=[1])
    conj = tabela(["Conjunto (prefixo)", "Features", "Candidatas", "IV máximo"],
                  [(f"<code>{e(c['conjunto'])}__</code>", num(c["features"]), num(c["candidatas"]), num(c["iv_max"], 3)) for c in TRI["por_conjunto"]],
                  numericas=[1, 2, 3])
    top = TRI["top"][:25]
    tab_top = tabela(["#", "Variável", "Recomendação", "IV", "KS", "Gini DES", "Gini OOS", "gap (p.p.)", "% nulo"],
                     [(str(t["ranking"]), f"<code>{e(t['variavel'])}</code>", e(t["recomendacao"]), num(t["iv"], 3), num(t["ks"], 3),
                       num(t["gini_woe"], 3), num(t["gini_validacao"], 3), num(t["gap_gini"], 2), num(t["pct_nulo"], 1))
                      for t in top], numericas=[3, 4, 5, 6, 7, 8], classe="compacta")
    grafico_iv = barras_horizontais([t["variavel"][:46] for t in top[:20]], [t["iv"] for t in top[:20]], "IV das 20 primeiras (DES)",
                                    fmt=lambda v: num(v, 3))
    tab_susp = tabela(["Variável", "IV", "AUC bruta", "AUC WoE", "IV < 0,5", "AUC < 0,85", "Liberada"],
                      [(f"<code>{e(s['variavel'])}</code>", num(s["iv"], 3), num(s["auc_bruto"], 3), num(s["auc_woe"], 3),
                        "sim" if s["iv_abaixo_limite"] else "<strong>não</strong>", "sim" if s["auc_abaixo_limite"] else "<strong>não</strong>",
                        "sim" if s["liberada"] else "<strong>não</strong>") for s in sorted(susp, key=lambda s: -(s["iv"] or 0))[:30]],
                      numericas=[1, 2, 3], classe="compacta")
    tab_red = tabela(["Removida", "Motivo (método, valor, mantida)"], [(f"<code>{e(x['variavel'])}</code>", e(x["motivo"])) for x in red["exemplos"][:25]],
                     classe="compacta")
    perfil_dados = (DOC / "fase_3_1" / "perfil_dados.md")
    tempos_lote = [v for k, v in TRI["tempos"].items() if k.startswith("lote_")]
    salvar("fase_3_1", "fase_3_1_relatorio.html", "V3 · Fase 3.1: triagem com o data_profiler",
           f"Skill data-profiler (data_profiler {TRI['versoes']['data_profiler']}, kit {TRI['versoes']['claude_agents']}) nas 1.232 features da base da V2.", [
               ("resumo", "Resumo", resumo),
               ("dados", "Perfil da base (agente dados)", f"""<p>Antes da triagem, o agente <code>dados</code> do kit perfilou a base só com leitura
(grão, escala, sentinelas, joins, maturidade). Relatório completo, com as consultas: <code>{e(str(perfil_dados.relative_to(V3)))}</code>.</p>
<ul><li><code>case_id</code> único em <code>base_features</code> e <code>dados_com_score</code>; join 1:1 sem perda dos dois lados.</li>
<li>Taxa do contrato <code>st__eir_270L</code> é <strong>anual</strong>: PMT com <code>eir/12</code> reproduz a parcela (erro mediano 5,7%; 0,12% em COL)
contra 310% supondo mensal.</li>
<li>Por tipo de crédito: REL (rotativo) concentra os nulos de taxa e prazo; COL tem 28% de juro zero real; em CAL a parcela fica ~14% acima
da teórica (tarifa/seguro). O mix muda no tempo (REL 12,9% → 9,4%; CAL 21,1% → 27,6%).</li>
<li>São 1.232 colunas de feature (1.217 + 15 flags <code>tem__</code>); todas as 22 safras com target.</li></ul>"""),
               ("eleicao", "Eleição (profile)", eleicao + """<p class="sub">Configuração <code>pct_nulos_max_eleita=95</code>: nulo = "sem registro na
fonte", e o pacote mede o poder do nulo. O padrão de 5% descartaria quase todo o bureau antes de medir (ensaio da fase 3.0).</p>"""),
               ("poder", "Poder preditivo", recomendacao + classes + conj + grafico_iv + tab_top +
                f"""<p class="sub">Binning ótimo (optbinning, monotonicidade automática) ajustado em DES e reaplicado na OOS. KS/Gini em 0–1;
<code>gap</code> = Gini DES − Gini OOS em p.p. Tempo por lote: {num(min(tempos_lote), 0)}–{num(max(tempos_lote), 0)} s.</p>
<p>Os cortes saem da <strong>DES inteira</strong> (sem safra de referência): com referência em jan/2019, 150 variáveis sem dado no mês
ficavam com IV de "tem/não tem dado" (apontamento do agente revisor). Por isso as colunas de estabilidade por safra do pacote
(<code>cv_iv</code>, <code>psi_faixas_max</code>) não são calculadas aqui: a estabilidade entra na fase 3.2, na etapa de PSI da seleção do
Yggdrasil e no PSI de rating por safra, e na descrição por safra do <code>profile</code>.</p>"""),
               ("vazamento", "Investigação das suspeitas de vazamento", f"""<p>A regra do pacote marca por nome; a skill manda investigar antes
de seguir. A evidência vem dos dados, em três frentes:</p>
<ol><li>limites do próprio pacote para vazamento por dado: IV &gt; 0,5 ou AUC &gt; 0,85 — nenhuma das {len(susp)} chega perto;</li>
<li>corte temporal: as {TRI['dias_desde']['colunas']} variáveis "dias desde" da base têm mínimo {TRI['dias_desde']['minimo_geral']} dia
(violações: {len(TRI['dias_desde']['violacoes'])});</li>
<li>famílias: {len(TRI['familias_suspeitas'])} colunas de origem; {TRI['datas_das_familias']} datas dessas mesmas famílias também ficam antes da decisão.</li></ol>
<p>Resultado: <strong>{sum(s['liberada'] for s in susp)} de {len(susp)} liberadas</strong>. São históricos de atraso de contratos anteriores, lidos
do bureau na data da decisão — o tipo de variável que um modelo comportamental deve usar.</p>""" + tab_susp),
               ("redundancia", "Redundância", f"""<p>Pearson, Spearman e V de Cramér na DES inteira entre as {red['avaliadas']} candidatas
(Selecionar + Revisar). Em cada par acima do limite sai a de menor IV. VIF máximo entre as {red['avaliadas']}: {num(red['vif_max'], 0)} — a
multicolinearidade que a seleção do scorecard (fase 3.2) trata de novo, com VIF ≤ 5.</p>
<p>Duplicatas reais da base da V2 que a redundância expôs: nascimento em duas fontes (<code>cb__birthdate</code> = <code>pe__birth</code>),
<code>tenor</code> = <code>pmtnum</code>, <code>interestrate</code> = <code>eir</code>, agregações <code>ap2</code> = <code>ap</code>, última solicitação em duas
fontes. Não mudam o resultado da V2 (o funil dela eliminava por correlação de WoE), mas são features a limpar no pipeline.</p>""" + tab_red),
               ("saidas", "Saídas", f"""<ul><li><code>candidatas.json</code>: {TRI['candidatas_finais']} variáveis para a modelagem;</li>
<li><code>base_candidatas.parquet</code>: {TRI['colunas_base_modelagem']} colunas × 1.526.659 casos (todas as partições, com as variáveis do contrato e as PDs
dos 6 modelos da V2);</li><li><code>cortes.json</code>: os cortes de WoE de todas as variáveis, para reaplicar com <code>aplicar_woe</code>;</li>
<li>resumo, faixas, PSI e pares em parquet. Tudo em <code>G:/Meu Drive/Projetos/TCC_Risco_Credito/dados/v3/fase_3_1</code> (fora do git).</li></ul>"""),
           ])
    g = Grafo("V3 · Fase 3.1 — triagem com o data_profiler", "Base inteira de 2019 em Polars, lotes de 100 colunas; holdout fora das decisões.",
              [("Entradas", [No("base", "Base da V2 exportada", ["1.526.659 casos", "1.232 features + PDs da V2"], "gold", "<p>Exportação retomável, conferida contra a spine.</p>"),
                             No("dados", "Agente dados", ["grão 1:1", "eir anual"], "config", "<p>Perfil só de leitura.</p>"),
                             No("spark", "Tentativa em Spark", ["95 min numa agregação", "cancelada"], "alerta", "<p>16 estatísticas × ~1.100 colunas num passo.</p>")]),
               ("data_profiler (Polars)", [No("prof", "profile", [f"{eleitas} eleitas"], "task", "<p>Cobertura ≥ 5%.</p>"),
                                           No("pp", "poder_preditivo", [f"{rec.get('Selecionar', 0)} selecionar · {rec.get('Revisar', 0)} revisar"], "task", "<p>DES × OOS.</p>"),
                                           No("vz", "Vazamento", [f"{len(susp)} suspeitas", "todas liberadas"], "resultado", "<p>IV, AUC e corte temporal.</p>"),
                                           No("cr", "correlate", [f"{red['removidas']} redundantes"], "task", "<p>Pearson, Spearman, Cramér.</p>")]),
               ("Saídas", [No("cand", "candidatas.json", [f"{TRI['candidatas_finais']} variáveis"], "resultado", "<p>Para a 3.2.</p>"),
                           No("bm", "base_candidatas.parquet", [f"{TRI['colunas_base_modelagem']} colunas"], "gold", "<p>Todas as partições.</p>"),
                           No("ct", "cortes.json", ["WoE reaplicável"], "relatorio", "<p>aplicar_woe.</p>")])],
              [Aresta("base", "prof"), Aresta("dados", "prof"), Aresta("prof", "pp", "dep"), Aresta("pp", "vz", "dep"), Aresta("vz", "cr", "dep"),
               Aresta("cr", "cand"), Aresta("cr", "bm"), Aresta("pp", "ct")], rodape="Relatório: fase_3_1_relatorio.html.")
    g.html(DOC / "fase_3_1" / "fase_3_1_grafo.html")
    g.excalidraw(DOC / "fase_3_1" / "fase_3_1_grafo.excalidraw")


# ============================================================================ 3.2
def rel_3_2():
    v3 = HOLD[V3_NOME]
    sel = RES["selecao"]
    coefs = RES["coeficientes"]
    motivos_sexo = sum(n for k, n in RES["motivos_holdout"].items() if k.startswith("pe__sex_738L"))
    top_motivo = max(RES["motivos_holdout"].items(), key=lambda kv: kv[1])[0] if RES["motivos_holdout"] else ""
    aviso_sexo = ("" if "pe__sex_738L" not in sel["finais"] else
                  f"<li><strong>Atenção:</strong> <code>pe__sex_738L</code> entrou pelo critério estatístico e é o primeiro motivo de "
                  f"{num(motivos_sexo)} clientes do holdout{' — o motivo mais frequente' if top_motivo.startswith('pe__sex_738L') else ''}. "
                  "A decisão de 16/10/2026 (manter por ora) continua valendo; para uso real, ela sai.</li>")
    resumo = cartoes([
        ("Gini no holdout (2020)", num(v3["gini"], 3), f"V2 scorecard: {num(HOLD['V2 · scorecard (@champion)']['gini'], 3)}"),
        ("KS no holdout", num(v3["ks"], 3), f"IC AUC [{num(v3['auc_ic'][0], 3)}; {num(v3['auc_ic'][1], 3)}]"),
        ("Variáveis", str(len(sel["finais"])), "todas com β < 0 e p ≤ 0,05"),
        ("VIF máximo", num(max(x["vif"] for x in RES["vif"]), 2), "limite 5"),
    ]) + f"""<p>Escopo decidido em 22/10/2026: os boostings não foram retreinados — os 5 modelos não lineares da V2 continuam como desafiantes e
entram pelas PDs gravadas. A V3 usa o Yggdrasil no que a V2 não tinha: scorecard com seleção de comitê, ratings testados, backtest por safra,
calibração com IC de Jeffreys, motivos por cliente e régua em SQL.</p>
<ul><li>No holdout, o scorecard da V3 <strong>{leitura('V2 · scorecard (@champion)')}</strong> o scorecard da V2 (Δ Gini {ic('V2 · scorecard (@champion)')})
e <strong>{leitura('V2 · XGBoost monotônico (@challenger)')}</strong> o XGBoost monotônico (Δ {ic('V2 · XGBoost monotônico (@challenger)')}) — sendo uma
logística de {len(sel['finais'])} variáveis. Diferenças com IC pareado por bootstrap.</li>
<li>Régua em SQL idêntica ao <code>predict</code>: diferença máxima de score {RES['sql']['diferenca_max_score']:.1e} e {pct(RES['sql']['rating_igual'], 0)} dos ratings iguais
em {num(RES['sql']['linhas_testadas'])} linhas do holdout.</li>
{aviso_sexo}</ul>"""
    funil = tabela(["Etapa", "Entrada", "Saída"], [(e(f["etapa"]), num(f["n_entrada"]), num(f["n_saida"])) for f in sel["funil_base"] + sel["funil_redundancia"][1:]],
                   numericas=[1, 2]) + (f"<p>Depois do ajuste, o laço de sinal e p-valor tirou {len(sel['removidas_sinal_p'])}: </p>" +
                                        tabela(["Variável", "Motivo", "β", "p"], [(f"<code>{e(r['variavel'])}</code>", e(r["motivo"]), num(r["coef"], 3), num(r["p_valor"], 4))
                                                                                  for r in sel["removidas_sinal_p"]], numericas=[2, 3], classe="compacta"))
    tab_coef = tabela(["Variável", "β (sobre o WoE)", "Odds ratio", "p"], [(f"<code>{e(c['variavel'])}</code>", num(c["coef"], 4), num(c["odds_ratio"], 3),
                                                                           num(c["p_valor"], 4)) for c in coefs], numericas=[1, 2, 3], classe="compacta")
    hold = tabela(["Modelo", "AUC", "IC 95% AUC", "Gini", "KS", "Δ Gini V3 − modelo [IC pareado]"],
                  [(e(h["modelo"]), num(h["auc"], 4), f"[{num(h['auc_ic'][0], 4)}; {num(h['auc_ic'][1], 4)}]", f"<strong>{num(h['gini'], 4)}</strong>" if h["modelo"] == V3_NOME else num(h["gini"], 4),
                    num(h["ks"], 4), "—" if h["modelo"] not in CMP else f"{num(CMP[h['modelo']]['dif_gini'], 4)} [{num(CMP[h['modelo']]['dif_inf'], 4)}; {num(CMP[h['modelo']]['dif_sup'], 4)}]"
                    + (" *" if h["modelo"] in CMP and CMP[h["modelo"]]["significativa"] else "")) for h in RES["holdout"]], numericas=[1, 3, 4])
    periodo = tabela(["Modelo", "Gini OOT_A", "Gini OOT_B"], [(e(m), num(next(p["gini"] for p in RES["holdout_periodo"] if p["modelo"] == m and p["periodo"] == "OOT_A"), 4),
                                                              num(next(p["gini"] for p in RES["holdout_periodo"] if p["modelo"] == m and p["periodo"] == "OOT_B"), 4)) for m in HOLD],
                     numericas=[1, 2])
    cal = tabela(["Modelo", "PD média", "Taxa de maus", "Slope", "Intercepto", "HL p-valor"],
                 [(e(n), pct(c["pd_media"], 2), pct(c["taxa_maus"], 2), num(c["slope"], 3), num(c["intercepto"], 3), num(c["hl_p_valor"], 4))
                  for n, c in RES["calibracao_holdout"].items()], numericas=[1, 2, 3, 4, 5])
    rh = {r["rating_v3_scorecard"]: r for r in RES["ratings_holdout"]}
    ratings = tabela(["Rating", "n (DES)", "Taxa DES", "Taxa validação", "Teste", "n holdout", "Taxa holdout", "PD média holdout"],
                     [(e(r["rating"]), num(r["n"]), pct(r["event_rate_DES"], 2), pct(r["event_rate_OOT"], 2), e(r["status_teste"]),
                       num(rh.get(r["rating"], {}).get("n")), pct(rh[r["rating"]]["maus"] / rh[r["rating"]]["n"], 2) if r["rating"] in rh else "—",
                       pct(rh.get(r["rating"], {}).get("pd_media"), 2)) for r in RES["ratings"]], numericas=[1, 2, 3, 5, 6, 7])
    viz = tabela(["Par", "Amostra", "p-valor", "Veredito"], [(e(v["par"]), e(v["amostra"]), num(v["p_valor"], 4), e(v["veredito"])) for v in RES["ratings_vizinhos"]],
                 numericas=[2], classe="compacta")
    bt = RES["backtest"]
    graf_bt = linhas([b["safra"] for b in bt], [("PD prevista", "--serie-1", [b["previsto_medio"] for b in bt]), ("Taxa realizada", "--serie-2", [b["realizado_medio"] for b in bt])],
                     "Backtest por safra (DES + validação)", fmt_y=lambda v: pct(v, 1))
    tab_bt = tabela(["Safra", "n", "Previsto", "Realizado", "IC realizado", "Status"], [(b["safra"], num(b["n"]), pct(b["previsto_medio"], 2), pct(b["realizado_medio"], 2),
                                                                                         f"[{pct(b['ic_low'], 2)}; {pct(b['ic_high'], 2)}]", e(b["status"])) for b in bt], numericas=[1, 2, 3])
    conf = tabela(["Faixa de PD", "n", "PD média", "Observada", "IC Jeffreys", "Calibrado"],
                  [(f"({num(c['faixa']['left'], 4)}; {num(c['faixa']['right'], 4)}]" if isinstance(c["faixa"], dict) else e(str(c["faixa"])), num(c["n"]), pct(c["p_medio"], 2),
                    pct(c["taxa_observada"], 2), f"[{pct(c['ic_inf'], 2)}; {pct(c['ic_sup'], 2)}]", "sim" if c["calibrado"] else "<strong>não</strong>")
                   for c in RES["confiabilidade_holdout"]], numericas=[1, 2, 3])
    mot = tabela(["Motivo 1 (variável e direção)", "Clientes"], [(f"<code>{e(k)}</code>", num(v)) for k, v in RES["motivos_holdout"].items()], numericas=[1])
    arv = tabela(["Amostra", "n", "Taxa de default", "KS", "AUC", "Gini"], [(e(a["amostra"]), num(a["n"]), pct(a["taxa_default"], 2), num(a["KS"], 3), num(a["AUC"], 3), num(a["Gini"], 3))
                                                                        for a in RES["arvore"]["metricas"]], numericas=[1, 2, 3, 4, 5])
    deg = RES["degradacao_validacao_holdout"]
    salvar("fase_3_2", "fase_3_2_relatorio.html", "V3 · Fase 3.2: scorecard de comitê com o Yggdrasil",
           f"Skill data-science (Yggdrasil {RES['versoes']['yggdrasil']}) sobre as {RES['n_candidatas']} candidatas da fase 3.1; holdout de 2020 com {num(v3['n'])} casos.", [
               ("resumo", "Resumo", resumo),
               ("contrato", "Contrato das amostras", tabela(["Amostra da skill", "Partição", "Casos"], [("DES", "DES (2019)", num(RES["amostras"]["DES"])),
                                                                                                       ("OOT (validação)", "OOS (2019)", num(RES["amostras"]["OOT"])),
                                                                                                       ("HOLDOUT", "OOT (2020)", num(RES["amostras"]["HOLDOUT"]))], numericas=[2])),
               ("selecao", "Seleção de variáveis", funil + """<p class="sub">Seleção padrão da skill (missing → constante → categóricas → IV → PSI →
monotonia → correlação), 1º ajuste, VIF (exclui &gt; 5) e backward por parcimônia — essas duas exigem um modelo ajustado —, novo ajuste e o
laço que retira coeficiente positivo sobre o WoE (sinal invertido pela colinearidade) e p-valor &gt; 0,05.</p>"""),
               ("coef", "Coeficientes", tab_coef + f"<p class='sub'>Intercepto {num(RES['intercepto'], 4)}. WoE = ln(%bons/%maus): β negativo = WoE alto reduz a PD.</p>"),
               ("holdout", "Discriminação no holdout", hold + periodo + f"""<p class="sub">* diferença demonstrada (IC pareado por bootstrap, 200 reamostras).
Degradação validação → holdout (<code>shift_significance</code>): AUC {num(deg['valor_ref'], 4)} → {num(deg['valor_cmp'], 4)}, {e(deg['significancia'])}.</p>"""),
               ("calibracao", "Calibração", cal + conf + f"""<p>Hosmer-Lemeshow rejeita (p &lt; 0,05) em {sum(c['hl_p_valor'] < 0.05 for c in RES['calibracao_holdout'].values())}
de {len(RES['calibracao_holdout'])} modelos — com 456 mil casos e a mudança de nível entre OOT_A e OOT_B, rejeitar é o esperado; por isso o slope, o
intercepto e a tabela de confiabilidade por faixa com IC de Jeffreys (PD individual do cliente, não a do rating), que mostram onde a
calibração erra. Na validação de 2019 (OOS), HL = {num(RES['hosmer_lemeshow_validacao']['statistic'], 1)}
(p = {num(RES['hosmer_lemeshow_validacao']['p_value'], 4)}).</p>"""),
               ("backtest", "Backtest por safra", graf_bt + tab_bt),
               ("ratings", "Ratings", ratings + viz + """<p class="sub">Quantis com fusão por teste de inversão (<code>build_ratings</code>). O teste entre
vizinhos verifica se cada par de ratings adjacentes tem taxas diferentes; par que não separa deveria ser fundido.</p>"""),
               ("motivos", "Motivos de recusa (holdout)", mot + "<p class='sub'>Variável que mais pesa contra o cliente no score, com a direção (+/−) do valor.</p>"),
               ("revisao", "Revisão (agente revisor)", "" if not REV else "<p>" + e(next(r for r in REV["notebooks"] if "modelagem" in r["notebook"])["apontamentos"])
                + "</p><p><strong>Ação:</strong> " + e(next(r for r in REV["notebooks"] if "modelagem" in r["notebook"])["acao"]) + "</p>"),
               ("arvore", "Árvore de segmentação", arv + "<p>Régua explicável com até 3 níveis sobre as variáveis do scorecard, exportada em SQL (<code>arvore.sql</code>).</p>"),
               ("producao", "Exportação e registro", f"""<ul><li><code>scorecard_logit.sql</code> (fórmula) e <code>scorecard_regua.sql</code> (ratings) em
<code>v3/documentacao/fase_3_2/</code>; conferidos contra o <code>predict</code> em {num(RES['sql']['linhas_testadas'])} linhas: diferença máxima
{RES['sql']['diferenca_max_score']:.1e}, ratings {pct(RES['sql']['rating_igual'], 0)} iguais.</li>
<li>MLflow local: run <code>{e(RES['mlflow']['run_id'])}</code> com os artefatos {', '.join(f'<code>{e(a)}</code>' for a in RES['mlflow']['artefatos'])};
sem <code>model_log_error</code>.</li><li><code>seg.save</code> em <code>dados/v3/fase_3_2/scorecard</code>; holdout pontuado (PD, score, rating e motivo
da V3 + PDs da V2 + variáveis do contrato) em <code>holdout_pontuado.parquet</code> para a fase 3.3.</li></ul>"""),
           ])
    g = Grafo("V3 · Fase 3.2 — scorecard de comitê com o Yggdrasil", f"Gini no holdout {num(v3['gini'], 3)}; SQL idêntico ao predict; boostings da V2 como desafiantes.",
              [("Entradas", [No("cand", "Candidatas da 3.1", [f"{RES['n_candidatas']} variáveis"], "resultado", ""),
                             No("v2", "PDs da V2", ["6 modelos"], "gold", "")]),
               ("Yggdrasil", [No("sel", "Seleção de comitê", [f"→ {len(sel['finais'])} variáveis", "VIF ≤ 5, β < 0, p ≤ 0,05"], "task", ""),
                              No("rat", "Ratings", [f"{len(RES['ratings'])} faixas"], "task", ""),
                              No("arv", "Árvore", ["3 níveis"], "task", "")]),
               ("Saídas", [No("hold", "Holdout 2020", [f"Gini {num(v3['gini'], 3)}", f"+{num(CMP['V2 · scorecard (@champion)']['dif_gini'], 3)} vs V2 scorecard"], "resultado", ""),
                           No("sql", "Régua em SQL", ["idêntica ao predict"], "resultado", ""),
                           No("ml", "MLflow", ["artefato registrado"], "relatorio", ""),
                           No("hp", "holdout_pontuado", ["para a 3.3"], "gold", "")])],
              [Aresta("cand", "sel"), Aresta("sel", "rat", "dep"), Aresta("sel", "arv", "dep"), Aresta("rat", "hold"), Aresta("v2", "hold"),
               Aresta("rat", "sql"), Aresta("sel", "ml"), Aresta("rat", "hp")], rodape="Relatório: fase_3_2_relatorio.html.")
    g.html(DOC / "fase_3_2" / "fase_3_2_grafo.html")
    g.excalidraw(DOC / "fase_3_2" / "fase_3_2_grafo.excalidraw")


# ============================================================================ 3.3
def rel_3_3():
    pr = ECO["premissas"]
    ap = ECO["apetite"]
    sw = ECO["swaps"]
    nomes = list(ECO["politicas"])
    g1 = sw[f"{nomes[0]} → {nomes[1]}"]
    g2 = sw[f"{nomes[0]} → {nomes[2]}"]
    pior_bt = []
    for n, p in ECO["politicas"].items():
        fx = "faixa__" + p["pd"]
        b = min(p["backtest"], key=lambda b: b[fx])
        pior_bt.append((b["actual_unit_risk"], b["unit_cash_margin_rate"]))
    quad = {t["swap_set"]: t for t in g2["tabela"]}
    so_a, so_b = quad.get("só A aprova"), quad.get("só B aprova")
    leitura_v3 = ("" if not (so_a and so_b) else
                  f"os {num(so_b['total_contratos'])} clientes que a V3 aprova no lugar dos da campeã têm {pct(so_b['default_rate'], 2)} de maus contra "
                  f"{pct(so_a['default_rate'], 2)} e ticket médio de {num(so_b['avg_ticket'], 0)} contra {num(so_a['avg_ticket'], 0)} u.m.")
    resumo = cartoes([
        ("Contratos no holdout", num(ECO["holdout"]["com_contrato"]), f"de {num(ECO['holdout']['contratos'])} (rotativo REL fora)"),
        ("Corte econômico", "nenhum", "toda faixa tem margem positiva"),
        ("Campeã → desafiante", mil(g1["ganho"]), "u.m., mesma aprovação (90%)"),
        ("Premissas que invertem", str(len(ECO["premissas_que_invertem"])), "no tornado"),
    ]) + f"""<p>Cadeia da skill <code>analise-credito</code>: PD → perda esperada em valor → margem unitária em NPV → corte → swap, em unidades
monetárias da base (u.m.). Premissas ao mês: hurdle {pct(pr['hurdle_am'], 1)}, funding {pct(pr['funding_am'], 1)}, imposto {pct(pr['imposto'], 0)}, LGD
{pct(pr['lgd'], 0)} — todas no tornado. A perda segue o método da skill (PD × LGD × EAD, EAD = parcela × prazo, com juros); a do
<code>contract_pnl</code> do pacote não foi usada porque o multiplicador dela é calibrado para outra carteira.</p>
<ul><li><strong>Nenhuma faixa dá prejuízo.</strong> Com a precificação da Home Credit, até a pior faixa de cada modelo, com
{pct(min(x[0] for x in pior_bt), 1)} a {pct(max(x[0] for x in pior_bt), 1)} de maus, tem margem realizada de {pct(min(x[1] for x in pior_bt), 1)} a
{pct(max(x[1] for x in pior_bt), 1)}. A LGD de equilíbrio da pior faixa fica entre {num(min(e_[0]['lgd_equilibrio'] for e_ in ECO['lgd_equilibrio'].values()), 2)}
e {num(max(e_[0]['lgd_equilibrio'] for e_ in ECO['lgd_equilibrio'].values()), 2)} (perder mais de 100% da exposição): o corte econômico aprova todos. Recusar
aqui é decisão de apetite de risco, não de margem.</li>
<li><strong>Com a mesma aprovação (cada modelo recusa os seus 10% de maior PD), trocar a campeã (scorecard da V2) pela desafiante (XGBoost
monotônico) ganha {mil(g1['ganho'])} u.m.</strong> no holdout; nenhuma premissa do tornado inverte o sinal.</li>
<li>Campeã → scorecard da V3: {mil(g2['ganho'])} u.m.; {leitura_v3}.</li></ul>"""
    tabs_pol = ""
    for n, p in ECO["politicas"].items():
        fx = "faixa__" + p["pd"]
        bt = {b[fx]: b for b in p["backtest"]}
        eq = {x[fx]: x for x in ECO["lgd_equilibrio"][n]}
        linhas_ = [(str(b[fx]), num(b["total_contracts"]), pct(bt[b[fx]]["actual_unit_risk"], 2), num(b["avg_contract_size"], 0),
                    pct(b["unit_cash_margin_rate"], 2), pct(bt[b[fx]]["unit_cash_margin_rate"], 2), num(eq[b[fx]]["lgd_equilibrio"], 2))
                   for b in sorted(p["forward"], key=lambda b: b[fx])]
        tabs_pol += f"<h3>{e(n)}</h3>" + tabela(["Faixa (1 = pior)", "Contratos", "Maus (realizado)", "Ticket médio", "Margem rel. forward",
                                                  "Margem rel. backtest", "LGD de equilíbrio"], linhas_, numericas=[1, 2, 3, 4, 5, 6], classe="compacta")
    apet = tabela(["Política (recusa os 10% de maior PD)", "Aprovação", "Maus aprovados", "Margem total (u.m.)", "Margem relativa"],
                  [(e(n), pct(a["taxa_aprovacao"], 1), pct(a["taxa_maus_aprovados"], 3), mil(a["margem_total"]), pct(a["margem_relativa"], 2)) for n, a in ap.items()],
                  numericas=[1, 2, 3, 4])
    sem = ECO["politicas"][nomes[0]]["sem_politica"]
    tabs_sw = ""
    for k, s in sw.items():
        tabs_sw += f"<h3>{e(k)}: ganho {mil(s['ganho'])} u.m.</h3>" + tabela(["Quadrante", "Contratos", "Maus", "Ticket médio", "Margem total"],
                                                                         [(e(t["swap_set"]), num(t["total_contratos"]), pct(t["default_rate"], 2), num(t["avg_ticket"], 0), mil(t["total_margin"]))
                                                                          for t in s["tabela"]], numericas=[1, 2, 3, 4], classe="compacta")
    torn = tabela(["Premissa", "Baixo", "Ganho (baixo)", "Alto", "Ganho (alto)", "Amplitude"],
                  [(e(t["parameter"]), num(t["low_value"], 3), mil(t["result_low"]), num(t["high_value"], 3), mil(t["result_high"]), mil(t["swing"])) for t in ECO["tornado"]],
                  numericas=[1, 2, 3, 4, 5])
    mix = tabela(["Tipo", "Aprovado (campeã)", "Contratos", "Maus", "Ticket médio", "Margem total", "Margem relativa"],
                 [(e(m["st__credtype_322L"]), "sim" if m["aprovado"] else "não", num(m["contratos"]), pct(m["taxa_maus"], 2), num(m["ticket_medio"], 0), mil(m["margem_total"]),
                   pct(m["margem_relativa"], 2)) for m in ECO["mix_campea"]], numericas=[2, 3, 4, 5, 6])
    salvar("fase_3_3", "fase_3_3_relatorio.html", "V3 · Fase 3.3: economia de crédito e política",
           "Skill analise-credito + credit_analytics sobre o holdout de 2020; corte decidido pela perda esperada e conferido pela realizada.", [
               ("resumo", "Resumo", resumo),
               ("metodo", "Método e premissas", tabela(["Componente", "Como", "Fonte"], [
                   ("Receita de juros (NPV)", "(parcela × prazo − principal) ÷ prazo × fator de anuidade(hurdle)", "<code>contract_pnl</code>, linha a linha"),
                   ("Funding (NPV)", "empréstimo espelho: PMT(principal, funding, prazo) × prazo − principal", "regra da skill"),
                   ("Perda", "PD (forward) ou target (backtest) × LGD × EAD; EAD = parcela × prazo", "regra da skill"),
                   ("Métrica de corte", "margem ÷ total do contrato, por faixa, mínimo 100 contratos", "<code>_band_aggregate</code>, <code>find_cutoff</code>"),
                   ("Faixas", "decis de PD com cortes de DES (V2); ratings do Yggdrasil (V3); faixa 1 = pior", "—"),
               ]) + f"<p class='sub'>Fora da conta: {', '.join(f'{num(f['contratos'])} {e(f['st__credtype_322L'])}' for f in ECO['holdout']['fora_da_conta'])} sem prazo ou parcela.</p>"),
               ("faixas", "Margem por faixa e corte econômico", tabs_pol + """<p>A margem relativa não é monotônica: as faixas de menor risco rendem
menos que as do meio, porque bom cliente toma crédito mais barato — o efeito que a skill antecipa ("GH não é monotônico em NPV").</p>"""),
               ("apetite", "Política de apetite e swap", apet + f"<p class='sub'>Sem política: maus {pct(sem['taxa_maus_aprovados'], 3)}, margem {mil(sem['margem_total'])} u.m.</p>" + tabs_sw),
               ("tornado", "Tornado: qual premissa inverte a recomendação?", torn + f"""<p><strong>Pergunta de comitê:</strong> nenhuma das premissas,
nos intervalos testados, inverte o ganho da troca campeã → desafiante (base {mil(ECO['ganho_base'])} u.m.). A recomendação é robusta às premissas
econômicas; o que pode invertê-la é a discriminação (as PDs), medida na fase 3.2.</p>"""),
               ("mix", "Mix por tipo de crédito", mix + "<p class='sub'>Rotativo (REL) fora da conta de parcelas. Agregados sempre por tipo: o mix muda entre 2019 e 2020.</p>"),
           ])
    g = Grafo("V3 · Fase 3.3 — economia de crédito", "PD → perda em valor → margem em NPV → corte → swap; premissas no tornado.",
              [("Entradas", [No("hp", "Holdout pontuado", [f"{num(ECO['holdout']['com_contrato'])} contratos"], "gold", ""),
                             No("pr", "Premissas", [f"hurdle {pct(pr['hurdle_am'], 1)} · LGD {pct(pr['lgd'], 0)}"], "config", "")]),
               ("credit_analytics", [No("pnl", "P&L por contrato", ["economia.py"], "task", ""), No("fx", "Faixas e corte", ["nenhuma negativa"], "task", ""),
                                     No("sw", "Swap (apetite 90%)", [f"campeã→desafiante {mil(g1['ganho'])}"], "task", ""), No("tn", "Tornado", ["nada inverte"], "task", "")]),
               ("Conclusões", [No("c1", "Sem corte econômico", ["LGD de equilíbrio > 1"], "resultado", ""), No("c2", "Trocar pelo XGBoost monotônico", [f"+{mil(g1['ganho'])} u.m."], "resultado", "")])],
              [Aresta("hp", "pnl"), Aresta("pr", "pnl"), Aresta("pnl", "fx", "dep"), Aresta("fx", "sw", "dep"), Aresta("sw", "tn", "dep"), Aresta("fx", "c1"), Aresta("tn", "c2")],
              rodape="Relatório: fase_3_3_relatorio.html.")
    g.html(DOC / "fase_3_3" / "fase_3_3_grafo.html")
    g.excalidraw(DOC / "fase_3_3" / "fase_3_3_grafo.excalidraw")


# ============================================================================ final
def rel_final():
    v3 = HOLD[V3_NOME]
    g1 = ECO["swaps"][next(iter(ECO["swaps"]))]
    resumo = cartoes([
        ("V1", "AUC treino 0,624", "grão errado, vazamento"),
        ("V2 · melhor (XGBoost)", num(HOLD["V2 · XGBoost sem restrição"]["gini"], 3), "Gini holdout 2020"),
        ("V3 · scorecard de comitê", num(v3["gini"], 3), f"{len(RES['selecao']['finais'])} variáveis, SQL validado"),
        ("Troca de política", mil(g1["ganho"]), "u.m. no holdout"),
    ]) + """<p>Três versões do mesmo trabalho: a V1 (PySpark local) com os problemas de grão e vazamento catalogados; a V2 (Databricks) que
refez o pipeline sem vazamento e avaliou seis modelos fora do tempo; e a V3, que aplicou as skills de data science do kit
<code>claude-agents</code> sobre a base da V2 e respondeu a pergunta que faltava: quanto vale, em dinheiro, a escolha do modelo.</p>"""
    comp = tabela(["", "V1", "V2", "V3"], [
        ("Onde roda", "PySpark local (Windows)", "Databricks (bundle, Jobs, UC, MLflow)", "Polars/pandas local + Databricks como fonte"),
        ("Base", "3,28 mi linhas para 1,53 mi casos", "1 linha por caso, 1.232 features point-in-time", "a da V2 (exportada e conferida)"),
        ("Seleção", "na base inteira, não aplicada", "funil em DES (Spark + optbinning)", "data_profiler na base inteira + seleção de comitê do Yggdrasil"),
        ("Validação", "split aleatório por linha", "holdout fora do tempo (2020)", "o mesmo holdout, IC pareado contra a V2"),
        ("Melhor scorecard (Gini holdout)", "—", num(HOLD["V2 · scorecard (@champion)"]["gini"], 3), num(v3["gini"], 3)),
        ("Produção", "não persistido", "MLflow + Unity Catalog", "régua em SQL idêntica ao predict, motivos por cliente"),
        ("Política e valor", "—", "—", f"swap campeã → desafiante {mil(g1['ganho'])} u.m.; sem corte econômico"),
    ])
    skills = tabela(["Skill / agente", "Onde", "O que entregou"], [
        ("setup-empresa", "3.0", "contexto do projeto em <code>v3/contexto/</code>"),
        ("estilo-analise", "3.1–3.3", "3 notebooks com 5 células, asserts, sem output, aprovados no <code>check_nb</code>"),
        ("agente dados", "3.1", "perfil de grão, sentinelas e a taxa anual do contrato"),
        ("data-profiler", "3.1", f"{TRI['candidatas_finais']} candidatas; {len(TRI['suspeitas'])} suspeitas de vazamento liberadas por evidência; {TRI['redundancia']['removidas']} redundantes"),
        ("data-science", "3.2", f"scorecard de {len(RES['selecao']['finais'])} variáveis, ratings, backtest, calibração, motivos, SQL"),
        ("analise-credito", "3.3", "margem em NPV por faixa, apetite, swap, tornado, LGD de equilíbrio"),
        ("agente revisor", "3.4", "revisão dos três notebooks com contexto limpo" + (f": {e(REV['resumo'])}" if REV else "")),
    ])
    achados = """<ol>
<li><strong>Kit:</strong> o backend Spark do <code>data_profiler</code> não escala para tabelas largas (agregação única por coluna); o padrão de
5% de nulos para eleger descarta o bureau; o Yggdrasil 0.0.22 desalinha a monotonicidade na CV temporal quando há categóricas (one-hot por
dobra) e a etapa <code>vif</code> exige modelo ajustado.</li>
<li><strong>Base da V2:</strong> features duplicadas (nascimento em duas fontes, <code>tenor</code> = <code>pmtnum</code>, <code>ap2</code> = <code>ap</code>);
taxa do contrato anual; regras próprias por tipo de crédito (REL sem prazo, COL com juro zero, CAL com tarifa embutida).</li>
<li><strong>Modelo:</strong> o scorecard de comitê """ + leitura("V2 · XGBoost monotônico (@challenger)") + """ o XGBoost monotônico da V2
(Δ Gini """ + ic("V2 · XGBoost monotônico (@challenger)") + """); a variável de sexo """ + ("volta a entrar" if "pe__sex_738L" in RES["selecao"]["finais"] else "não entrou") + """
— decisão pendente para uso real.</li>
<li><strong>Política:</strong> a precificação cobre o risco em todas as faixas; com a mesma aprovação, trocar o scorecard da V2 pelo XGBoost
monotônico vale """ + mil(ECO["swaps"][next(iter(ECO["swaps"]))]["ganho"]) + """ u.m. no holdout.</li>
<li><strong>Free Edition:</strong> a cota de compute cai sem aviso e resultados grandes da API de SQL expiram no meio do download — por isso a V3
roda local sobre uma exportação retomável.</li></ol>"""
    revisao = ("<p>Revisão ainda não registrada.</p>" if not REV else
               tabela(["Notebook", "Veredito", "Apontamentos", "Ação"], [(f"<code>{e(r['notebook'])}</code>", e(r["veredito"]), e(r["apontamentos"]), e(r["acao"])) for r in REV["notebooks"]]))
    salvar("fase_3_4", "v3_relatorio_final.html", "TGB — relatório final V1 × V2 × V3",
           "Risco de crédito (Home Credit): do pipeline original ao modelo de comitê e à política em dinheiro.", [
               ("resumo", "Resumo", resumo), ("comparacao", "V1 × V2 × V3", comp), ("skills", "As skills aplicadas", skills),
               ("revisao", "Revisão (agente revisor)", revisao), ("achados", "Achados", achados),
               ("fases", "Documentação por fase", tabela(["Fase", "Relatório", "Grafo"], [(f, f"<code>v3/documentacao/fase_{f.replace('.', '_')}/fase_{f.replace('.', '_')}_relatorio.html</code>",
                                                                                         f"<code>fase_{f.replace('.', '_')}_grafo.html</code> + <code>.excalidraw</code>") for f in ("3.0", "3.1", "3.2", "3.3")])),
           ])
    g = Grafo("TGB — V1 × V2 × V3", "Do pipeline original ao modelo de comitê e à política em dinheiro.",
              [("V1", [No("v1", "V1 · PySpark local", ["AUC treino 0,624", "72 problemas catalogados"], "alerta", "")]),
               ("V2", [No("v2", "V2 · Databricks", [f"Gini {num(HOLD['V2 · XGBoost sem restrição']['gini'], 3)} (XGBoost)", "6 modelos no holdout"], "resultado", "")]),
               ("V3", [Grupo("v3", "V3 · skills do kit", [No("t", "3.1 triagem", [f"{TRI['candidatas_finais']} candidatas"], "task", ""),
                                                          No("m", "3.2 scorecard", [f"Gini {num(v3['gini'], 3)}"], "task", ""),
                                                          No("p", "3.3 política", [f"{mil(g1['ganho'])} u.m."], "task", "")], "task", "")])],
              [Aresta("v1", "v2", "dep"), Aresta("v2", "v3", "dep")], rodape="Relatório: v3_relatorio_final.html.")
    g.html(DOC / "fase_3_4" / "v3_grafo_final.html")
    g.excalidraw(DOC / "fase_3_4" / "v3_grafo_final.excalidraw")


if __name__ == "__main__":
    for f in (rel_3_1, rel_3_2, rel_3_3, rel_final):
        f()
    for p in sorted(DOC.glob("fase_3_[1-4]/*.htm*")) + sorted(DOC.glob("fase_3_[1-4]/*.excalidraw")):
        print(f"{p.relative_to(DOC)}: {p.stat().st_size / 1024:.0f} KB")
