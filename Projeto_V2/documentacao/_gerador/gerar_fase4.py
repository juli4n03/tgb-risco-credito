"""
Fase 4 (entrega): relatório final consolidado e grafo do pipeline completo, a partir dos dados das fases 1-3
e de `fase_4/dados_fase4.json` (dashboard e execução ponta a ponta).

    fase_4/fase4_relatorio_final.html
    fase_4/fase4_grafo.html
    fase_4/fase4_grafo.excalidraw

    py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase4.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grafo import Aresta, Grafo, Grupo, No  # noqa: E402
from relatorio import cartoes, compacto, e, num, pagina, pct, tabela  # noqa: E402

DOC = Path(__file__).resolve().parents[1]
F1 = json.loads((DOC / "fase_1" / "dados_fase1.json").read_text(encoding="utf-8"))
F2 = json.loads((DOC / "fase_2" / "dados_fase2.json").read_text(encoding="utf-8"))
F3 = json.loads((DOC / "fase_3" / "dados_fase3.json").read_text(encoding="utf-8"))
F4 = json.loads((DOC / "fase_4" / "dados_fase4.json").read_text(encoding="utf-8")) if (DOC / "fase_4" / "dados_fase4.json").exists() else {}
PASTA = DOC / "fase_4"

MET = {(m["modelo"], m["recorte"]): m for m in F3["metricas"]}
# Desafiante: XGBoost monotônico (skill data-science); dados antigos só têm o XGBoost sem restrição.
DESAF = "xgboost_mono" if any(m["modelo"] == "xgboost_mono" for m in F3["metricas"]) else "xgboost"
NOME_DESAF = "XGBoost monotônico" if DESAF == "xgboost_mono" else "XGBoost"
EST = {(x["modelo"], x["recorte"]): x for x in F3["estabilidade"]}
CAL = {(c["modelo"], c["recorte"]): c for c in F3["calibracao"]}
POP = F1["inventario"] and next(i for i in F1["inventario"] if i["fonte"] == "train_base")["linhas_bronze"]
LINHAS_BRONZE = sum(i["linhas_bronze"] for i in F1["inventario"])
N_FEAT = sum(1 for d in F2["dicionario"] if d["tipo_feature"] != "flag")
N_VARS = len(F3["coeficientes"])
DESC = sum(r["descartados"] for r in F2["corte"])
TOTAL_HIST = sum(r["registros"] for r in F2["corte"])
FUNIL = Counter(f["etapa_saida"] or "aprovada" for f in F3["funil"])
def _dur(x):
    """Soma das tasks quando houve repair run (o tempo de relógio inclui a espera entre tentativas)."""
    return x.get("duracao_tarefas_min") or x["duracao_min"]


def _dur_fase3():
    """Fase 3: tasks da execução completa, sobrepostas pelas que rodaram na execução dos modelos adicionais (--only)."""
    dur = {x["task"]: x["duracao_min"] for x in F3["execucao"]["tasks"] if x["estado"] == "SUCCESS"}
    dur.update({x["task"]: x["duracao_min"] for x in F3.get("execucao_adicionais", {}).get("tasks", []) if x["estado"] == "SUCCESS"})
    return sum(dur.values())


T = {"f1": _dur(F1["execucao_ingestao"]) + _dur(F1["execucao_perfil"]), "f2": _dur(F2["execucao"]), "f3": _dur_fase3()}
MOD3 = {m["modelo"]: m for m in F3["modelos"]}
NOMES = {"scorecard": "Scorecard (logística WoE)", "xgboost_mono": "XGBoost monotônico", "xgboost": "XGBoost sem restrição",
         "lightgbm_mono": "LightGBM monotônico", "catboost": "CatBoost", "ebm": "EBM"}
MODELOS = sorted(MOD3, key=lambda m: -MET[(m, "OOT")]["gini"])
ADIC = [m for m in ("lightgbm_mono", "catboost", "ebm") if m in MOD3]
CMP = {(c["modelo"], c["recorte"]): c for c in F3.get("comparacao", [])}
_YGG = DOC / "fase_3" / "verificacao_yggdrasil.json"
YGG = json.loads(_YGG.read_text(encoding="utf-8")) if _YGG.exists() else None


def g(m, r):
    return MET[(m, r)]["gini"]


def secao_resumo():
    TEXTO_ADIC = (f"Mais {len(ADIC)} modelos de comparação ({', '.join(NOMES[m] for m in ADIC)}, alias <code>@candidato</code>) rodam num "
                  f"<code>for_each</code>; nenhum supera o {NOME_DESAF} de forma relevante.") if ADIC else ""
    h = cartoes([
        ("Linhas na bronze", compacto(LINHAS_BRONZE), "17 fontes do Kaggle"),
        ("População", num(POP), "1 linha por case_id"),
        ("Features point-in-time", num(N_FEAT), f"{compacto(DESC)} registros futuros descartados"),
        ("Variáveis no scorecard", str(N_VARS), f"funil de {num(len(F3['funil']))} features"),
        ("Gini no holdout (2020)", num(g('scorecard', 'OOT'), 3), f"{NOME_DESAF}: {num(g(DESAF, 'OOT'), 3)}"),
        ("Tempo de processamento", f"{num(sum(T.values()), 0)} min", "fases 1 a 3, serverless"),
    ])
    h += f"""<p>A V2 refaz o TCC <em>Análise Comportamental de Clientes usando Big Data</em> sobre o Databricks, do parquet do Kaggle ao modelo
registrado, em quatro fases executadas como Jobs serverless definidos em bundle. Cada fase tem um relatório descritivo, um grafo
interativo e um arquivo Excalidraw em <code>Projeto_V2/documentacao/</code>.</p>
<ul>
<li><strong>Fase 1</strong>: 17 fontes viraram tabelas gerenciadas no Unity Catalog ({num(LINHAS_BRONZE)} linhas, conferidas contra a origem);
a população ({num(POP)} casos) ganhou uma partição DES/OOS/OOT determinística; o perfil de todas as {num(len(F1['colunas']))} variáveis
revelou datas de consulta, sentinelas, fontes que mudam de cobertura e o deslocamento de até 14 dias.</li>
<li><strong>Fase 2</strong>: um pipeline declarativo (Lakeflow) gera {len(F2['conjuntos'])} conjuntos de features com corte temporal; {pct(DESC / TOTAL_HIST, 1)}
dos registros de histórico tinham data na decisão ou depois e foram descartados.</li>
<li><strong>Fase 3</strong>: funil de seleção só em DES, scorecard WoE com {N_VARS} variáveis (<code>@champion</code>) e XGBoost (<code>@challenger</code>),
registrados no MLflow/Unity Catalog e avaliados no holdout de 2020: Gini {num(g('scorecard', 'OOT'), 3)} (scorecard) e {num(g(DESAF, 'OOT'), 3)} ({NOME_DESAF}, <code>@challenger</code>){' — o XGBoost sem restrição, registrado como referência, chega a ' + num(g('xgboost', 'OOT'), 3) if DESAF != 'xgboost' else ''}.
{TEXTO_ADIC}</li>
<li><strong>Fase 4</strong>: execução ponta a ponta, dashboard de acompanhamento e esta consolidação.</li>
</ul>"""
    return h


def secao_arquitetura():
    camadas = [
        ("<code>workspace.tcc_bronze</code>", "17 tabelas, uma por fonte", "Fase 1", "datas em DATE, comentários do dicionário, liquid clustering"),
        ("<code>workspace.tcc_silver</code>", "<code>spine</code> + 15 <code>features_*</code>", "Fases 1 e 2", "1 linha por case_id; features são materialized views"),
        ("<code>workspace.tcc_gold</code>", "<code>base_features</code>, <code>base_woe</code>, <code>dados_com_score</code>", "Fases 2 e 3", "base de modelagem, WoE e escores"),
        ("<code>workspace.tcc_ml</code>", "contrato, dicionário, binning, funil, coeficientes, modelos", "Fases 2 e 3", "decisões e modelos registrados"),
        ("<code>workspace.tcc_relatorios</code>", "inventário, perfis, validações, métricas, PSI/CSI, calibração, faixas", "Fases 1 a 3", "fonte das tabelas do TCC e do dashboard"),
    ]
    jobs = [
        ("<code>tcc_v2_fase1</code>", "preparar → ingestão (for_each × 17) → validar → spine → perfil", f"{num(T['f1'], 1)} min"),
        ("<code>tcc_v2_fase2</code>", "contrato → pipeline declarativo (15 views + gold) → validar → perfil", f"{num(T['f2'], 1)} min"),
        ("<code>tcc_v2_fase3</code>", "binning e funil → modelos (MLflow/UC) → modelos adicionais (for_each × 3) → junção → avaliação"
         if ADIC else "binning e funil → modelos (MLflow/UC) → avaliação", f"{num(T['f3'], 1)} min"),
        ("<code>tcc_v2_ponta_a_ponta</code>", "dispara as fases 1, 2 e 3 em sequência (run_job_task)",
         f"{num(F4['ponta_a_ponta']['duracao_min'], 1)} min" if F4.get("ponta_a_ponta") else "—"),
    ]
    painel = F4.get("dashboard", {})
    return f"""<h3>Camadas no Unity Catalog</h3>
{tabela(["Schema", "Conteúdo", "Produzido por", "Observação"], camadas)}
<h3>Jobs (bundle <code>databricks.yml</code> + <code>resources/</code>)</h3>
{tabela(["Job", "Tasks", "Duração medida"], jobs, numericas=[2])}
<h3>Dashboard</h3>
<p>{('AI/BI dashboard <strong>' + e(painel.get('nome', '')) + '</strong>: ' + f'<a href="{painel["url"]}">{painel["url"]}</a>' + ' (definido no bundle, sobre as tabelas de <code>tcc_relatorios</code>).') if painel.get('url') else 'Ver <code>Projeto_V2/dashboard/</code>.'}</p>
<h3>Documentação por fase</h3>
{tabela(["Fase", "Relatório", "Grafo", "Excalidraw"], [
        (str(i), f"<code>fase_{i}/fase{i}_relatorio{'_final' if i == 4 else ''}.html</code>", f"<code>fase_{i}/fase{i}_grafo.html</code>",
         f"<code>fase_{i}/fase{i}_grafo.excalidraw</code>") for i in (1, 2, 3, 4)])}"""


def _delta(m):
    c = CMP.get((m, "OOT"))
    if not c:
        return "—"
    return f"{'+' if c['dif_gini'] >= 0 else ''}{num(c['dif_gini'], 3)} [{num(c['dif_inf'], 3)}; {num(c['dif_sup'], 3)}]"


def secao_v1v2():
    linhas = [
        ("DS-01", "Grão: base de modelagem com 3,28 mi linhas para 1,53 mi casos; split por linha",
         f"Spine com 1 linha por case_id; toda base nasce de LEFT JOIN a partir dela; validado em cada fase ({num(POP)} = casos distintos)."),
        ("DS-02", "Vazamento: features ancoradas no fim do mês, eventos depois da decisão",
         f"Corte temporal por âncora e por coluna; {num(DESC)} registros descartados; nenhuma feature 'dias desde' &lt; 1."),
        ("DS-03", "Binning, IV e seleção na base inteira",
         "Funil e binning ajustados só em DES; estabilidade medida dentro de 2019; OOT intocado."),
        ("DS-04/05", "Sem OOT; randomSplit por linha; DES/OOS descartado",
         "Partição DES/OOS/OOT por hash gravada na spine; avaliação no holdout de 2020 (OOT_A e OOT_B)."),
        ("DS-06", "37,8% dos casos sem features (Missing codifica a safra)",
         "Features para todas as safras; cobertura por safra medida (Fases 1 e 2) e CSI no holdout (Fase 3)."),
        ("DS-07", "monotonic_trend='ascending' colapsava 167 de 234 variáveis",
         "optbinning com 'auto_asc_desc' e bins ≥ 5%; fallback sem tendência registrado."),
        ("DS-09", "Seleção calculada e não aplicada",
         f"Funil codificado com etapa e motivo por variável (tcc_ml.funil_selecao): {FUNIL.get('no_scorecard', N_VARS)} no scorecard."),
        ("ENG-01/02", "Linhagem quebrada; artefatos sem produtor",
         "Toda tabela tem um produtor num Job versionado; execução ponta a ponta a partir do parquet."),
        ("ENG-03", "Join que perdia as features de person",
         "Join único da spine com os 15 conjuntos; flags tem__&lt;conjunto&gt;."),
        ("ENG-15 a 20", "Releituras, toPandas/collect, loops pareados, 7 joins com checkpoint",
         f"Uma agregação por fonte (pipeline), Arrow → Polars no driver só para o binning; fases 1–3 em {num(sum(T.values()), 0)} min."),
        ("ENG-26", "Modelo não persistido",
         f"{len(MOD3)} modelos no MLflow + Unity Catalog (pd_scorecard@champion, pd_{DESAF}@challenger, demais como referência ou "
         "candidato); o pyfunc do scorecard reproduz o escore do Spark."),
    ]
    return f"""<p>Os problemas mais graves do catálogo de 72 itens (<code>TCC_Recomendacoes_Melhorias.md</code> da V1) e como a V2 os resolveu,
com a evidência que está nas tabelas e relatórios.</p>
{tabela(["ID", "Problema na V1", "Como a V2 resolveu (evidência)"], linhas)}
<h3>Resultado</h3>
{tabela(["", "V1", "V2 (scorecard)", f"V2 ({NOME_DESAF})"], [
        ("AUC / Gini", "AUC treino 0,624 (Gini 0,248)", f"Gini OOT {num(g('scorecard', 'OOT'), 3)} · OOS {num(g('scorecard', 'OOS'), 3)}",
         f"Gini OOT {num(g(DESAF, 'OOT'), 3)} · OOS {num(g(DESAF, 'OOS'), 3)}"),
        ("KS", "0,178 (teste aleatório)", f"OOT {num(MET[('scorecard', 'OOT')]['ks'], 3)}", f"OOT {num(MET[(DESAF, 'OOT')]['ks'], 3)}"),
        ("Validação", "randomSplit por linha, com vazamento", "holdout fora do tempo, sem vazamento", "holdout fora do tempo, sem vazamento"),
        ("Estabilidade (competição)", "não medida", num(EST[('scorecard', 'OOT (holdout)')]['metrica'], 3), num(EST[(DESAF, 'OOT (holdout)')]['metrica'], 3)),
    ])}
<p class="sub">Os números da V1 não são comparáveis (grão errado, vazamento, avaliação aleatória). A comparação honesta é a da V2 entre os modelos, no holdout.</p>
<h3>Todos os modelos da V2 no holdout</h3>
{tabela(["Modelo", "Alias", "Variáveis", "Gini OOT", "KS OOT", "Estabilidade", "Δ Gini vs scorecard [IC 95% pareado]"],
        [(NOMES.get(m, m), f"<code>@{MOD3[m]['alias']}</code>", str(MOD3[m]['n_variaveis']), num(g(m, 'OOT'), 3), num(MET[(m, 'OOT')]['ks'], 3),
          num(EST[(m, 'OOT (holdout)')]['metrica'], 3), _delta(m)) for m in MODELOS],
        numericas=[2, 3, 4, 5], classe="compacta")}
<p class="sub">Detalhes, importância das variáveis e a leitura da comparação estão na seção de comparação do relatório da Fase 3.</p>"""


def secao_achados():
    return f"""<ol>
<li><strong>Datas de consulta</strong> (<code>recorddate</code>, <code>responsedate_*</code>…) ficam sempre 0 a +14 dias depois da decisão: descartadas como
metadado (Fase 1 → regra da Fase 2).</li>
<li><strong>Deslocamento de até 14 dias</strong> entre as datas da base e a decisão: corte estrito (&lt;), conservador.</li>
<li><strong>Bureau A</strong> mistura contrato ativo e encerrado na mesma linha e o dicionário descreve as datas de início ao contrário do dado:
âncora unificada (739D, senão 181D).</li>
<li><strong>Pares ano/mês do bureau A</strong> trocados em relação ao dicionário, verificados pela coocorrência de não nulos: (1139T, 158T) e (507T, 706T).</li>
<li><strong>Registros fiscais</strong>: três provedores em períodos diferentes; A e C têm a mesma escala e foram unificados; B (só 2020) ficou à parte.
Mesmo assim a cobertura de <code>fiscal_ac</code> cai no OOT_B — visível no CSI.</li>
<li><strong>Sentinelas</strong>: <code>a55475b1</code> (desconhecido), datas 1900/2098, valores em cirílico em <code>credit_bureau_b_1</code> (tratados nos nomes de feature).</li>
<li><strong>Presença na fonte já separa risco</strong> (bureau B: taxa de maus em DES de 6,1% com registro contra 3,0% sem).</li>
<li><strong>OOT_A é o período mais arriscado</strong> (4,41% de maus) e OOT_B o mais benigno (2,19%): a ordenação se mantém, o nível da PD não.</li>
</ol>"""


REPRO = json.loads((DOC / "fase_4" / "reprodutibilidade.json").read_text(encoding="utf-8")) if (DOC / "fase_4" / "reprodutibilidade.json").exists() else None


def secao_reprodutibilidade():
    pp = F4.get("ponta_a_ponta")
    h = ""
    if pp:
        h += f"""<h3>Execução ponta a ponta</h3>
<p>Job <code>tcc_v2_ponta_a_ponta</code>, run <code>{pp['run_id']}</code> em {pp['inicio'][:16].replace('T', ' ')} UTC: as três fases a partir do
parquet do Kaggle em <strong>{num(pp['duracao_min'], 1)} min</strong>, com sucesso.</p>
{tabela(["Task", "Estado", "Duração"], [(f"<code>{t['task']}</code>", t['estado'], f"{num(t['duracao_min'], 1)} min") for t in pp['tasks']], numericas=[2])}"""
    reex = F4.get("metricas_reexecucao")
    original = DOC / "fase_4" / "dados_fase3_original.json"   # Fase 3 como documentada antes da reexecução
    if reex and original.exists():
        antes = {(m["modelo"], m["recorte"]): m for m in json.loads(original.read_text(encoding="utf-8"))["metricas"]}
        h += f"""<h3>O que a reexecução revelou</h3>
<p>Comparando a execução ponta a ponta com a Fase 3 documentada: o XGBoost reproduziu (diferenças de Gini abaixo de 0,001), mas o scorecard
mudou — duas das 25 variáveis foram trocadas e o Gini no holdout passou de {num(antes[('scorecard', 'OOT')]['gini'], 3)} para
{num(next(m['gini'] for m in reex if m['modelo'] == 'scorecard' and m['recorte'] == 'OOT'), 3)}. O binning era idêntico (mesmos IV); a diferença
vinha da etapa 6: a amostra usada para medir a correlação entre WoE era tirada com <code>DataFrame.sample(seed)</code>, que depende do
particionamento — e o particionamento do serverless muda entre execuções. Correlações perto do corte de 0,70 decidiam diferente e a
eliminação para trás seguia outro caminho.</p>
<p><strong>Correção</strong>: amostra por hash do <code>case_id</code> (mesmo princípio da partição da spine) e leituras para o driver ordenadas
por <code>case_id</code> (a subamostragem do XGBoost depende da ordem das linhas).</p>
{tabela(["Modelo", "Recorte", "Gini (Fase 3)", "Gini (ponta a ponta, antes da correção)", "Diferença"],
        [(m["modelo"], m["recorte"], num(antes[(m['modelo'], m['recorte'])]['gini'], 4), num(m["gini"], 4),
          num(m["gini"] - antes[(m['modelo'], m['recorte'])]['gini'], 4)) for m in reex], numericas=[2, 3, 4], classe="compacta")}"""
    if REPRO:
        a, b = REPRO["rodadas"]
        ok = REPRO["mesmas_variaveis"] and REPRO["max_dif_gini"] < 1e-6
        h += f"""<h3>Verificação depois da correção</h3>
<div class="caixa {'ok' if ok else ''}"><p>Duas execuções seguidas do Job da Fase 3 (runs <code>{a['run_id']}</code> e <code>{b['run_id']}</code>):
{'mesmas variáveis no scorecard' if REPRO['mesmas_variaveis'] else '<strong>variáveis diferentes</strong>'}; maior diferença de Gini entre as
rodadas = {REPRO['max_dif_gini']:.2e}; maior diferença de coeficiente = {('%.2e' % REPRO['max_dif_coef']) if REPRO['max_dif_coef'] is not None else '—'};
funil {'idêntico' if REPRO['mesmo_funil'] else 'diferente'}.</p></div>
{tabela(["Modelo", "Recorte", "Gini rodada 1", "Gini rodada 2"],
        [(x["modelo"], x["recorte"], num(x["gini"], 6), num(y["gini"], 6)) for x, y in zip(a["metricas"], b["metricas"])],
        numericas=[2, 3], classe="compacta")}"""
    return h or "<p>Execução ponta a ponta ainda não registrada.</p>"


def secao_skills():
    ygg = ""
    if YGG:
        h = {x["modelo"]: x for x in YGG["holdout"]}
        ygg = (f": scorecard WoE do Yggdrasil com Gini {num(h['Yggdrasil · scorecard WoE']['gini'], 3)} "
               f"({len(YGG['selecionadas_scorecard'])} variáveis) contra {num(h['Fase 3 · scorecard']['gini'], 3)} do nosso; XGBoost monotônico "
               f"{num(h['Yggdrasil · XGBoost monotônico']['gini'], 3)} contra {num(h['Fase 3 · XGBoost monotônico']['gini'], 3)}. Mesma ordem de "
               "grandeza: o pipeline da V2 não deixa desempenho na mesa")
    return """<table><tbody>
<tr><td><strong>credit-analytics</strong></td><td>Definições de AUC (Mann-Whitney), Gini, KS, PSI por decis e tabela de calibração adotadas em
<code>tcc_metricas.py</code>, com o formato de documentação do pacote (o que mede, como ler, armadilhas, pergunta de comitê) e testes contra o sklearn.</td></tr>
<tr><td><strong>data-science</strong></td><td>Contrato de amostras (ajuste, validação, holdout intocado), WoE = ln(%bons/%maus), limites de IV e PSI, IC por bootstrap,
calibração (slope/intercept, Hosmer-Lemeshow), mínimo de 100 casos por faixa, direção da escala em toda tabela; checagens gravadas em
<code>tcc_relatorios.checagens_modelo</code>.</td></tr>
<tr><td><strong>data-science · Yggdrasil</strong></td><td>Verificação cruzada local com o motor da skill, nas mesmas linhas do holdout""" + ygg + """.
Monotonicidade nos boostings (XGBoost e LightGBM), com a direção tirada da taxa de maus por bin, como a skill pede para modelos de comitê.</td></tr>
<tr><td><strong>data-profiler</strong></td><td>Triagem de poder preditivo e de suspeita de vazamento nas variáveis candidatas. Achado: o pacote quebra com
Polars 2 (<code>cast(Date)</code> de texto) e funciona com <code>polars&lt;2</code>, fixado no ambiente local da skill.</td></tr>
<tr><td><strong>revisor</strong></td><td>Revisão de correção com contexto limpo antes da execução da Fase 3: 6 apontamentos (1 derrubaria o job, 5 mudariam números),
todos corrigidos e registrados no histórico do git.</td></tr>
<tr><td><strong>Plugin Databricks</strong></td><td>Bundles, Jobs (for_each, run_job_task, repair run), pipeline declarativo, MLflow + Unity Catalog e dashboard AI/BI.</td></tr>
</tbody></table>"""


def secao_reproduzir():
    return """<pre><code># na pasta Databricks/ (CLI da extensão do VS Code, perfil DEFAULT)
databricks bundle validate --strict -t dev -p DEFAULT
databricks bundle deploy -t dev -p DEFAULT
databricks bundle run tcc_v2_ponta_a_ponta -t dev -p DEFAULT   # Fase 1 -> 2 -> 3 a partir do parquet do Kaggle

# documentação (Python 3.12+, só stdlib para gerar; exportar precisa do workspace)
py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase1.py && py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase1.py
py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase2.py && py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase2.py
py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase3.py && py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase3.py
py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase4.py

# testes locais
py -3.12 tests/test_tcc_config.py && py -3.12 tests/test_tcc_metricas.py</code></pre>"""


def secao_proximos():
    return """<ul>
<li><strong>Texto do TCC</strong>: metodologia (spine, point-in-time, partição), funil, scorecard (coeficientes e binning da Fase 3), resultados no
holdout com IC, estabilidade por semana, calibração e limitações. As tabelas estão em <code>tcc_relatorios</code>.</li>
<li><strong>Variável de sexo no scorecard</strong> (<code>pe__sex_738L</code>): entrou pelo critério estatístico e foi <strong>mantida por
decisão de 16/10/2026</strong>. Ela só está no scorecard (fora das 150 variáveis dos boostings). Para o texto final, reajustar o scorecard sem
ela e reportar o efeito no Gini do holdout (cerca de 1h30; análise e base legal na seção de variáveis sensíveis do relatório da Fase 3).
A idade fica: risco monotônico, sem penalizar idosos.</li>
<li><strong>Recalibração de nível</strong> para a safra-alvo (intercepto), mantendo a ordenação: a PD média dos modelos fica abaixo da taxa de
maus no OOT_A e acima no OOT_B. O CatBoost mostra o custo disso: ganha do scorecard em cada período separado e perde no agregado.</li>
<li><strong>Skill data-profiler</strong>: incluir <code>polars&lt;2</code> no <code>restricoes.txt</code> (decisão sua, no repositório das skills).</li>
<li><strong>Repositório</strong>: o GitHub da V2 está privado; decidir o que publicar (sem material de terceiros).</li>
</ul>"""


def gerar_relatorio():
    secoes = [
        ("resumo", "1. Resumo do projeto", secao_resumo()),
        ("arquitetura", "2. Arquitetura entregue", secao_arquitetura()),
        ("v1v2", "3. V1 × V2", secao_v1v2()),
        ("achados", "4. Achados dos dados que viraram decisões", secao_achados()),
        ("reprodutibilidade", "5. Reprodutibilidade", secao_reprodutibilidade()),
        ("skills", "6. Skills e ferramentas aplicadas", secao_skills()),
        ("reproduzir", "7. Como reproduzir tudo", secao_reproduzir()),
        ("proximos", "8. Próximos passos", secao_proximos()),
    ]
    PASTA.mkdir(exist_ok=True)
    (PASTA / "fase4_relatorio_final.html").write_text(
        pagina("TCC V2 — relatório final", "Risco de crédito (Home Credit) no Databricks: do parquet ao modelo registrado, avaliado fora do tempo.", secoes),
        encoding="utf-8")


def gerar_grafo():
    k = No("kaggle", "Parquet do Kaggle", ["Volume v2_projeto", f"{compacto(LINHAS_BRONZE)} linhas"], "fonte", "<p>Home Credit – Credit Risk Model Stability.</p>")
    cfg = No("cfg", "Bundle + tcc_config.py", ["4 Jobs, 1 pipeline", "1 dashboard"], "config", "<p>Tudo versionado no git.</p>")
    f1 = Grupo("f1", "Fase 1 · tcc_v2_fase1", [
        No("f1a", "Ingestão e validação", ["17 fontes · for_each"], "task", "<p>Bronze conferida contra a origem.</p>"),
        No("f1b", "Spine + partição", [f"{num(POP)} casos"], "task", "<p>DES/OOS/OOT por hash.</p>"),
        No("f1c", "Perfil da bronze", [f"{num(len(F1['colunas']))} variáveis"], "task", "<p>Relatório da Fase 1.</p>"),
    ], "task")
    f2 = Grupo("f2", "Fase 2 · tcc_v2_fase2", [
        No("f2a", "Contrato (DES)", [f"{len(F2['contrato'])} colunas"], "task", "<p>Decisão por coluna.</p>"),
        No("f2b", "Pipeline declarativo", [f"{len(F2['conjuntos'])} views · {num(N_FEAT)} features"], "pipeline", "<p>Corte temporal e janelas.</p>"),
        No("f2c", "Validação e perfil", [f"{len(F2['validacao'])} checagens"], "task", "<p>Relatório da Fase 2.</p>"),
    ], "pipeline")
    f3 = Grupo("f3", "Fase 3 · tcc_v2_fase3", [
        No("f3a", "Binning e funil (DES)", [f"{FUNIL.get('no_scorecard', N_VARS)} no scorecard"], "task", "<p>optbinning + funil.</p>"),
        No("f3b", "Modelos", ["scorecard + XGBoost"], "task", "<p>MLflow + UC.</p>"),
        *([No("f3d", "Modelos adicionais", [f"for_each × {len(ADIC)}"], "task", "<p>" + ", ".join(NOMES[m] for m in ADIC) + ".</p>")] if ADIC else []),
        No("f3c", "Avaliação", ["holdout 2020"], "task", "<p>Relatório da Fase 3.</p>"),
    ], "task")
    uc = Grupo("uc", "Unity Catalog", [
        No("bronze", "tcc_bronze", ["17 tabelas"], "bronze", ""),
        No("silver", "tcc_silver", ["spine + 15 views"], "silver", ""),
        No("gold", "tcc_gold", ["base, WoE, escores"], "gold", ""),
        No("ml", "tcc_ml", ["contrato, funil, modelos"], "relatorio", ""),
        No("rel", "tcc_relatorios", ["métricas e perfis"], "relatorio", ""),
    ], "silver")
    r1 = No("r1", "pd_scorecard @champion", [f"Gini OOT {num(g('scorecard', 'OOT'), 3)}", f"{N_VARS} variáveis"], "resultado", "")
    r2 = No("r2", ("pd_xgboost_mono" if DESAF == "xgboost_mono" else "pd_xgboost") + " @challenger", [f"Gini OOT {num(g(DESAF, 'OOT'), 3)}"], "resultado", "")
    r3 = No("r3", f"Mais {len(MOD3) - 2} modelos", [f"{NOMES[m].split(' (')[0]} {num(g(m, 'OOT'), 3)}" for m in MODELOS if m not in ("scorecard", DESAF)],
            "resultado", "<p>Referência (@sem_restricao) e candidatos (@candidato).</p>")
    dash = No("dash", "Dashboard AI/BI", ["estabilidade, faixas,", "calibração"], "resultado", "")
    docs = No("docs", "Documentação", ["4 relatórios, 4 grafos,", "4 excalidraws"], "config", "")
    colunas = [("Entrada", [k, cfg]), ("Fases (Jobs)", [f1, f2, f3]), ("Unity Catalog", [uc]), ("Entregas", [r1, r2] + ([r3] if len(MOD3) > 2 else []) + [dash, docs])]
    arestas = [
        Aresta("f1", "f2", "dep"), Aresta("f2", "f3", "dep"), Aresta("kaggle", "f1"), Aresta("cfg", "f1"),
        Aresta("f1", "bronze"), Aresta("f1", "silver"), Aresta("f2", "silver"), Aresta("f2", "gold"), Aresta("f3", "gold"),
        Aresta("f3", "ml"), Aresta("f3", "rel"), Aresta("ml", "r1"), Aresta("ml", "r2"), *([Aresta("ml", "r3")] if len(MOD3) > 2 else []), Aresta("rel", "dash"), Aresta("rel", "docs"),
    ]
    gr = Grafo("TCC V2 — pipeline completo", f"Do parquet do Kaggle ao modelo registrado: três Jobs serverless encadeados ({num(sum(T.values()), 0)} min), "
               f"cinco schemas no Unity Catalog, {len(MOD3)} modelos no MLflow e um dashboard.", colunas, arestas,
               rodape="Relatório final: fase4_relatorio_final.html. Detalhes de cada fase em fase_1/, fase_2/ e fase_3/.")
    gr.html(PASTA / "fase4_grafo.html")
    gr.excalidraw(PASTA / "fase4_grafo.excalidraw")


if __name__ == "__main__":
    gerar_relatorio()
    gerar_grafo()
    for nome in ("fase4_relatorio_final.html", "fase4_grafo.html", "fase4_grafo.excalidraw"):
        print(f"{nome}: {(PASTA / nome).stat().st_size / 1024:.0f} KB")
