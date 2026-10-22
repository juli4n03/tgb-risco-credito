"""
Documentação da fase 3.0 da V3 (contexto, ambiente e plano), a partir de `fase_3_0/ambiente.json` e
`fase_3_0/ensaio_profiler.json`. Reaproveita os geradores de grafo e relatório da V2.

    fase_3_0/fase_3_0_relatorio.html · fase_3_0_grafo.html · fase_3_0_grafo.excalidraw

    py -3.13 v3/documentacao/_gerador/gerar_fase_3_0.py
"""

import json
import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V3.parent / "v2" / "Projeto_V2" / "documentacao" / "_gerador"))
from grafo import Aresta, Grafo, Grupo, No  # noqa: E402
from relatorio import cartoes, e, num, pagina, tabela  # noqa: E402

PASTA = V3 / "documentacao" / "fase_3_0"
AMB = json.loads((PASTA / "ambiente.json").read_text(encoding="utf-8"))
ENS = json.loads((PASTA / "ensaio_profiler.json").read_text(encoding="utf-8"))
PADRAO, COBERTURA = ENS["rodadas"]
REC = {r["recomendacao"]: r["len"] for r in COBERTURA["recomendacao"]}
REC_PADRAO = {r["recomendacao"]: r["len"] for r in PADRAO["recomendacao"]}
TESTES = AMB["testes"]
N_TESTES = sum(t.get("passed", 0) for t in TESTES.values())

SKILLS = [
    ("setup-empresa", "3.0", "Contexto do projeto em <code>v3/contexto/</code> (fontes, grão, sentinelas, premissas econômicas)",
     "<code>empresa.md</code>, <code>credito.md</code>"),
    ("estilo-analise", "todas", "Notebooks com 5 células, Polars lazy, joins com <code>validate=</code>, asserts, sem output",
     "<code>check_nb.py</code> do kit em todo notebook"),
    ("agente dados", "3.1", "Grão, escala, sentinelas e maturidade da base antes da triagem", "perfil curto, só leitura"),
    ("data-profiler", "3.1", "Profile, IV/KS/Gini por binning ótimo, estabilidade por safra, vazamento, redundância e VIF",
     "<code>data_profiler</code> 1.0.0 (Spark no Databricks + Polars local)"),
    ("data-science", "3.2", "Seleção, scorecard WoE, boostings monotônicos com tuning por safra, ratings, backtest, calibração, motivos, SQL",
     f"Yggdrasil {AMB['kit']['yggdrasil']}"),
    ("analise-credito", "3.3", "PD → perda esperada em valor → margem em NPV → corte por rating → swap V2 × V3, com sensibilidade",
     "<code>credit_analytics</code>"),
    ("agente revisor", "3.4", "Revisão de correção com contexto limpo, só o que muda número", "veredito por notebook"),
]


def secao_resumo():
    h = cartoes([
        ("Skills e agentes aplicados", str(len(SKILLS)), "kit claude-agents"),
        ("Commit do kit", AMB["kit"]["claude_agents"], "fixado em v3/lib/kit.py"),
        ("Testes das skills", f"{N_TESTES}/{N_TESTES}", "credit_analytics + data_profiler"),
        ("Candidatas no ensaio", num(ENS["candidatas"]), f"de {ENS['amostra']['variaveis']} variáveis da amostra"),
    ])
    h += f"""<p>A V3 aplica as skills de data science do kit <a href="https://github.com/juli4n03/claude-agents">claude-agents</a> sobre a base
de modelagem da V2. Esta fase prepara o terreno: o contexto do projeto no formato que as skills esperam, o ambiente com os pacotes
delas testados, a extração do Databricks para Polars, o bundle da V3 e um ensaio do <code>data_profiler</code> que já mudou a
configuração da triagem.</p>
<ul>
<li><strong>Repositório novo</strong>: <code>juli4n03/tgb-risco-credito</code> (privado), com a V1 em <code>v1/</code> e a V2 em <code>v2/</code>
importadas com o histórico (<code>git subtree</code>, 30 commits) e a V3 em <code>v3/</code>.</li>
<li><strong>Configuração mudada pelo ensaio</strong>: o limite padrão de nulos do pacote (5%) elegeria {REC_PADRAO.get('Revisar', 0) + REC_PADRAO.get('Selecionar', 0)}
variáveis de {ENS['amostra']['variaveis']}; com cobertura mínima de 5% (o critério da V2) são {ENS['candidatas']}.</li>
<li><strong>Dois achados para a fase 3.1</strong>: {len(ENS['suspeitas'])} variáveis de atraso do bureau marcadas como suspeitas de
vazamento pelo nome (e instáveis dentro de 2019), e {len(ENS['pares_perfeitos'])} pares de variáveis perfeitamente redundantes
gerados pela V2.</li>
<li><strong>Bloqueio do Free Edition</strong>: em 22/10/2026 o Databricks recusou compute ("Triggering new runs … is currently disabled
temporarily"). A 3.1 está pronta e roda quando a cota liberar.</li>
</ul>"""
    return h


def secao_skills():
    return tabela(["Skill / agente", "Fase", "O que faz na V3", "Instrumento"],
                  [(f"<strong>{e(s)}</strong>", f, o, i) for s, f, o, i in SKILLS])


def secao_ambiente():
    k = AMB["kit"]
    pac = AMB["pacotes"]
    return f"""<p>O kit não foi instalado no <code>~/.claude</code>: o <code>install.sh</code> troca por symlinks o <code>CLAUDE.md</code>, as
configurações, os agentes e os hooks globais da máquina, o que vai além do projeto. A V3 usa o kit a partir do clone local
<code>Projetos/GitHub/claude-agents</code>, fixado no commit <code>{e(AMB['kit_commit_esperado'])}</code>; <code>v3/lib/kit.py</code> confere
clone, commit e versões e falha cedo se algo divergir.</p>
{tabela(["Componente", "Versão / local", "Observação"], [
        ("claude-agents", f"<code>{e(k['claude_agents'])}</code>", "skills, agentes e <code>check_nb.py</code>"),
        ("Yggdrasil", e(k["yggdrasil"]), "cópia privada fixada pela skill <code>data-science</code>"),
        ("data_profiler", e(k["data_profiler"]), "local pelo clone; no Databricks por <code>pip</code> do GitHub no mesmo commit"),
        ("credit_analytics", "instalado em modo editável", "clone de <code>juli4n03/credit-analytics</code>"),
        ("venv da skill", "<code>~/.claude-local/venvs/data-science</code>", f"Python {e(AMB['python'])}; kernel Jupyter <code>data-science</code>"),
        ("polars · pandas · scikit-learn · mlflow", f"{pac['polars']} · {pac['pandas']} · {pac['scikit-learn']} · {pac['mlflow']}",
         "restrições da skill: <code>pandas&lt;3</code>, <code>scikit-learn&lt;1.8</code>, <code>mlflow&lt;3</code>; <code>polars&lt;2</code> pelo data_profiler"),
        ("lightgbm · xgboost · optuna · optbinning", f"{pac['lightgbm']} · {pac['xgboost']} · {pac['optuna']} · {pac['optbinning']}", ""),
    ])}
<h3>Testes dos pacotes das skills, neste ambiente</h3>
{tabela(["Pacote", "Comando", "Resultado"], [(k_, f"<code>{e(t['comando'])}</code>", e(t["resultado"])) for k_, t in TESTES.items()])}
<p class="sub">Os 6 testes de Spark do <code>data_profiler</code> ficam de fora localmente (sem Java/PySpark); o backend Spark é exercitado
pela própria fase 3.1 no Databricks.</p>
<h3>Instalado nesta fase</h3>
<p><code>nbformat</code>, <code>nbclient</code> e <code>ipykernel</code> (notebooks criados por código e executados para verificação, como pede a
<code>estilo-analise</code>), <code>pytest</code> e o <code>credit_analytics</code> em modo editável — tudo no venv da skill, nada no Python
principal.</p>"""


def secao_contexto():
    return """<p>A skill <code>setup-empresa</code> gera, numa entrevista curta, a parte privada do kit (<code>~/.claude/local/empresa.md</code> e
<code>credito.md</code>). Aqui a "empresa" é a base pública e o workspace do TCC, então os dois arquivos ficam versionados com o projeto em
<code>v3/contexto/</code> e não sobrescrevem o contexto de trabalho da máquina.</p>
<table><tbody>
<tr><td><strong>empresa.md</strong></td><td>Domínio e target; warehouse (Databricks Free Edition, CLI da extensão do VS Code, a função
<code>extrai()</code>); as cinco tabelas centrais da V2 com grão e partição; as sentinelas e armadilhas já verificadas (datas de consulta
+14 dias, bureau A invertido no dicionário, cirílico, fontes fiscais, OOT_A × OOT_B); convenções e proibições (a V3 só escreve em
<code>tcc_v3</code>).</td></tr>
<tr><td><strong>credito.md</strong></td><td>Variáveis do contrato atual (valor, parcela, número de parcelas, taxa) e as premissas que a
base não traz (moeda, hurdle, funding, LGD), todas marcadas como premissa com sensibilidade obrigatória; os parâmetros padrão do
<code>credit_analytics</code> são de outra operação e não valem aqui. Direção das escalas (PD alta = pior; score do Yggdrasil alto =
melhor) e a limitação do target sem data de default.</td></tr>
</tbody></table>
<p class="sub">Verificação pedida pela skill (schema e extração com <code>LIMIT 5</code>): o <code>extrai()</code> foi testado e
reconhece a cota esgotada (<code>ComputeIndisponivel</code>); a extração de teste roda junto com a fase 3.1.</p>"""


def secao_contrato():
    return tabela(["Amostra da skill", "Partição da V2", "Papel", "Entra no <code>ModelSegmenter</code>?"], [
        ("<code>DES</code>", "DES (70% de 2019)", "treino e cortes de binning", "sim"),
        ("<code>OOT</code> (validação)", "OOS (30% de 2019)", "tuning do Optuna, fusão de ratings", "sim"),
        ("<code>HOLDOUT</code>", "OOT_A + OOT_B (2020)", "teste final, nunca visto", "não: <code>seg.predict</code> no fim"),
    ]) + """<p>A amostra de validação da skill se chama "OOT", mas aqui ela é do mesmo período do treino: a V2 reservou 2020 inteiro como
holdout, e tirar parte dele para tuning quebraria a comparação V2 × V3. A consequência (o tuning não vê mudança de período) fica
declarada e é medida no holdout, que é o número que vai para o texto.</p>"""


def secao_ensaio():
    top = ENS["top"][:15]
    susp = ENS["suspeitas"]
    elei = lambda r: "; ".join(f"{x['variavel_eleita']} ({x['motivo'] or 'ok'}): {x['qtd']}" for x in r["eleicao"])  # noqa: E731
    rec = lambda r: ", ".join(f"{x['recomendacao']} {x['len']}" for x in r["recomendacao"])  # noqa: E731
    return f"""<p>Antes de gastar cota na base inteira, as chamadas da skill rodaram em Polars na amostra que a V2 exportou para a
verificação com o Yggdrasil: {num(ENS['amostra']['DES'][0])} casos de DES ({num(ENS['amostra']['DES'][1])} maus) e
{num(ENS['amostra']['OOS'][0])} de OOS, {ENS['amostra']['variaveis']} variáveis que passaram da etapa 5 do funil da V2. <strong>É um
ensaio</strong>: a triagem que vale é a da fase 3.1, nas 1.217 features.</p>
<h3>Regra de eleição: nulo como informação</h3>
{tabela(["Limite de nulos para eleger", "Eleição no profile", "Recomendação do poder preditivo", "Tempo"], [
        (f"{num(r['pct_nulos_max_eleita'], 0)}%{' (padrão do pacote)' if r is PADRAO else ' (cobertura ≥ 5%, critério da V2)'}",
         elei(r), rec(r), f"{num(r['segundos'], 1)} s") for r in (PADRAO, COBERTURA)], classe="compacta")}
<p>Na base de bureau, nulo quase sempre é "sem registro na fonte", e isso separa risco: o pacote mede o <code>poder_do_nulo</code> justamente
por isso. Com o padrão de 5%, a variável de maior IV da amostra seria descartada antes de ser medida. A triagem usa
<code>pct_nulos_max_eleita=95</code> — uma configuração do próprio pacote, sem consertar nada por fora, como a skill pede.</p>
<h3>As 15 primeiras do ranking (cobertura ≥ 5%)</h3>
{tabela(["#", "Variável", "Recomendação", "IV", "KS", "Gini (WoE)", "Gini validação", "gap_gini (p.p.)", "cv_iv", "Poder do nulo"],
        [(str(t['ranking']), f"<code>{e(t['variavel'])}</code>", e(t['recomendacao']), num(t['iv'], 3), num(t['ks'], 3), num(t['gini_woe'], 3),
          num(t['gini_validacao'], 3), num(t['gap_gini'], 2), num(t['cv_iv'], 2), num(t['poder_do_nulo'], 2)) for t in top],
        numericas=[3, 4, 5, 6, 7, 8, 9], classe="compacta")}
<p class="sub">KS e Gini na escala 0–1; <code>gap_gini</code> = Gini de DES − Gini da validação, em pontos percentuais. <code>cv_iv</code> &gt; 0,30 = IV instável entre safras.</p>
<h3>Suspeita de vazamento: {len(susp)} variáveis de atraso do bureau</h3>
<p>A regra do pacote marca por nome (<code>atraso</code>, <code>default</code>, <code>overdue</code>, <code>dpd</code>…) ou por IV &gt; 0,5 /
AUC &gt; 0,85. Todas as {len(susp)} marcadas aqui são por nome, com IV entre {num(min(s['iv'] for s in susp), 3)} e
{num(max(s['iv'] for s in susp), 3)} — nenhuma chega perto do limite de IV. A V2 garante o corte temporal (âncora anterior a
<code>date_decision</code>), então a hipótese é falso positivo de nome; a skill manda investigar antes de seguir, e a fase 3.1 vai
<strong>comprovar</strong> com os dados (datas das âncoras contra a decisão) em vez de liberar por argumento.</p>
<p>O que o ensaio mostrou além do nome: várias delas têm PSI das faixas entre 0,43 e 0,48 e ordem instável <strong>dentro de 2019</strong>.
Isso não é vazamento, é instabilidade — e é exatamente o que derrubaria uma variável boa no holdout.</p>
{tabela(["Variável", "IV", "Observação do pacote"], [(f"<code>{e(s['variavel'])}</code>", num(s['iv'], 3), e(s['obs'] or '')) for s in susp[:12]],
        numericas=[1], classe="compacta")}
<h3>{len(ENS['pares_perfeitos'])} pares perfeitamente redundantes gerados pela V2</h3>
{tabela(["Variável 1", "Variável 2", "Método", "Valor", "Observações em comum"],
        [(f"<code>{e(p['var_1'])}</code>", f"<code>{e(p['var_2'])}</code>", e(p['metodo']), num(p['valor'], 3), num(p['n_obs']))
         for p in ENS['pares_perfeitos']], numericas=[3, 4], classe="compacta")}
<p>Correlação 1 entre <code>ap__*</code> e <code>ap2__*</code> (contagens e datas do mesmo histórico de pedidos agregadas duas vezes), entre
<code>tenor</code> e <code>pmtnum</code> (mesmo conceito com dois nomes no Kaggle) e entre contagens. Não muda o resultado da V2 (o funil
dela eliminava por correlação de WoE), mas são candidatas desperdiçadas: a redundância do <code>data_profiler</code> resolve, e a fase 3.1
registra quais sobram. O par <code>fac__n_registros</code> × <code>cb__pmtcount_693L</code> tem só {num(next(p['n_obs'] for p in ENS['pares_perfeitos'] if p['var_1'] == 'fac__n_registros'))} observações em comum: correlação perfeita em base pequena, sem conclusão.</p>"""


def secao_engenharia():
    return """<table><tbody>
<tr><td><strong>Triagem na base inteira em Spark</strong></td><td>1,5 milhão de casos × 1.217 features. O backend Polars do pacote monta
uma consulta com todas as colunas e materializaria ~15 GB; esta máquina tem 16 GB. A skill indica Spark acima dessa escala.</td></tr>
<tr><td><strong><code>persistir=False</code></strong></td><td>O serverless do Databricks roda Spark Connect, que não aceita <code>cache()</code>.</td></tr>
<tr><td><strong>Correlação e VIF locais</strong></td><td>No Spark, o V de Cramér faz um <code>groupBy</code> por par de variáveis (horas de cota) e o
Spearman usa <code>pyspark.ml.stat.Correlation</code>. A fase 3.1 exporta DES restrita às candidatas e calcula a redundância em Polars,
na base de DES inteira (não em amostra).</td></tr>
<tr><td><strong>Extração</strong></td><td><code>v3/lib/extracao.py</code>: SQL Statements API com resultado em Arrow (links externos) direto para
Polars, com cache em parquet em <code>v3/dados/</code> (fora do git); erro de cota vira <code>ComputeIndisponivel</code>.</td></tr>
<tr><td><strong>Bundle próprio</strong></td><td><code>v3/databricks.yml</code> (<code>tgb_v3</code>), Job <code>tgb_v3_31_triagem</code>; escreve só em
<code>workspace.tcc_v3</code> (tabelas e o Volume <code>artefatos</code>). <code>bundle validate --strict</code> OK.</td></tr>
<tr><td><strong>Notebooks locais</strong></td><td><code>v3/notebooks/AAAAMMDD_nome.ipynb</code>, criados com <code>nbformat</code>, kernel
<code>data-science</code>, executados para verificação e entregues sem output, aprovados no <code>check_nb.py</code> do kit.</td></tr>
</tbody></table>"""


def secao_bloqueio():
    return """<p>Em 22/10/2026, sem nada rodando no workspace, o Databricks recusou as três formas de compute testadas:</p>
<ul>
<li>SQL warehouse: "The request could not be processed by the warehouse" e, ao ligar, "Cannot create the resource, please try again later";</li>
<li>Job serverless (<code>jobs submit</code>): "Triggering new runs for organization … is currently disabled temporarily".</li>
</ul>
<p>É o limite do Free Edition, não um erro de código. Um verificador tenta ligar o warehouse a cada 15 minutos; quando o Databricks
aceitar, a fase 3.1 roda. Nada da V3 depende de compute para ser escrito e validado (o bundle valida sem compute).</p>"""


def secao_proximos():
    return tabela(["Fase", "Skill", "Entrega"], [
        ("3.1", "agente dados + data-profiler", "Perfil da base; triagem nas 1.217 features; investigação das suspeitas de vazamento com as datas; redundância e VIF locais; lista final de candidatas"),
        ("3.2", "data-science", "Scorecard WoE e LightGBM/XGBoost monotônicos no Yggdrasil; ratings; backtest; calibração; motivos; régua em SQL validada no Databricks"),
        ("3.3", "analise-credito", "Perda esperada e margem em NPV por rating; corte; swap entre a política da V2 e a da V3; tornado das premissas"),
        ("3.4", "agente revisor", "Revisão de cada notebook com contexto limpo; relatório final V1 × V2 × V3"),
    ])


def gerar_relatorio():
    secoes = [(i, f"{n}. {t}", h) for n, (i, t, h) in enumerate([
        ("resumo", "Resumo", secao_resumo()),
        ("skills", "As skills do kit e onde cada uma entra", secao_skills()),
        ("ambiente", "Ambiente", secao_ambiente()),
        ("contexto", "Contexto do projeto (setup-empresa)", secao_contexto()),
        ("contrato", "Contrato das amostras", secao_contrato()),
        ("ensaio", "Ensaio do data_profiler na amostra da V2", secao_ensaio()),
        ("engenharia", "Decisões de engenharia", secao_engenharia()),
        ("bloqueio", "Bloqueio de compute do Free Edition", secao_bloqueio()),
        ("proximos", "Próximas fases", secao_proximos()),
    ], start=1)]
    (PASTA / "fase_3_0_relatorio.html").write_text(pagina(
        "V3 · Fase 3.0: contexto, ambiente e plano",
        f"TGB V3 — skills do kit claude-agents ({AMB['kit']['claude_agents']}) aplicadas sobre a base da V2. Ambiente registrado em {AMB['gerado_em'][:10]}.",
        secoes), encoding="utf-8")


def gerar_grafo():
    k = AMB["kit"]
    skills = Grupo("kit", f"Kit claude-agents @{k['claude_agents']}", [
        No("s_setup", "setup-empresa", ["contexto do projeto"], "config", "<p>Gera empresa.md e credito.md.</p>"),
        No("s_estilo", "estilo-analise", ["template de notebook", "check_nb.py"], "config", "<p>5 células, Polars lazy, validate=, asserts.</p>"),
        No("s_dados", "agente dados", ["grão, escala, sentinelas"], "config", "<p>Perfil curto, só leitura.</p>"),
        No("s_prof", "data-profiler", [f"data_profiler {k['data_profiler']}"], "config", "<p>Profile, IV/KS/PSI, vazamento, redundância.</p>"),
        No("s_ds", "data-science", [f"Yggdrasil {k['yggdrasil']}"], "config", "<p>Modelos, ratings, backtest, exportação.</p>"),
        No("s_cred", "analise-credito", ["credit_analytics"], "config", "<p>Perda, margem em NPV, corte, swap.</p>"),
        No("s_rev", "agente revisor", ["contexto limpo"], "config", "<p>Só o que muda número.</p>"),
    ], "config", "<p>Clone local fixado no commit; nada instalado no ~/.claude.</p>")
    entradas = [
        No("v2", "V2 · tcc_gold.base_features", ["1.526.659 casos", "1.217 features point-in-time"], "gold", "<p>Saída da Fase 2 da V2.</p>"),
        No("v2s", "V2 · dados_com_score", ["PD dos 6 modelos da V2"], "gold", "<p>Para comparar políticas na 3.3.</p>"),
        No("ctx", "v3/contexto", ["empresa.md · credito.md"], "config", "<p>Premissas marcadas como premissa.</p>"),
        No("lib", "v3/lib", ["extrai() → Polars", "kit.confere()"], "config", "<p>SQL Statements API em Arrow; detecção de cota.</p>"),
    ]
    fases = [
        No("f30", "3.0 · contexto e ambiente", [f"{N_TESTES}/{N_TESTES} testes", "bundle valida"], "resultado", "<p>Esta fase.</p>"),
        No("f31", "3.1 · triagem (Spark)", ["profile + poder preditivo", "export das candidatas"], "task", "<p>Job tgb_v3_31_triagem.</p>"),
        No("f32", "3.2 · modelagem (local)", ["Yggdrasil"], "task", "<p>DES / OOS como validação / holdout 2020.</p>"),
        No("f33", "3.3 · economia (local)", ["credit_analytics"], "task", "<p>Perda, margem, corte, swap.</p>"),
        No("f34", "3.4 · revisão e final", ["revisor + check_nb"], "task", "<p>Relatório V1 × V2 × V3.</p>"),
    ]
    achados = [
        No("a1", "Eleição por cobertura", [f"padrão: {REC_PADRAO.get('Revisar', 0) + REC_PADRAO.get('Selecionar', 0)} candidatas", f"cobertura ≥ 5%: {ENS['candidatas']}"],
           "alerta", "<p>pct_nulos_max_eleita=95 na triagem.</p>"),
        No("a2", "Suspeita de vazamento", [f"{len(ENS['suspeitas'])} variáveis de atraso", "por nome; instáveis em 2019"], "alerta",
           "<p>Comprovar com as datas na 3.1.</p>"),
        No("a3", "Redundância da V2", [f"{len(ENS['pares_perfeitos'])} pares com correlação 1"], "alerta", "<p>ap × ap2, tenor × pmtnum.</p>"),
        No("a4", "Free Edition sem compute", ["22/10/2026", "3.1 pronta, aguardando"], "alerta", "<p>Verificador a cada 15 min.</p>"),
    ]
    arestas = [
        Aresta("f30", "f31", "dep"), Aresta("f31", "f32", "dep"), Aresta("f32", "f33", "dep"), Aresta("f33", "f34", "dep"),
        Aresta("v2", "f31"), Aresta("v2s", "f33"), Aresta("ctx", "f30"), Aresta("lib", "f31"),
        Aresta("kit", "f30", rotulo="skills"), Aresta("f30", "a1"), Aresta("f30", "a2"), Aresta("f30", "a3"), Aresta("f31", "a4"),
    ]
    g = Grafo("V3 · Fase 3.0 — contexto, ambiente e plano",
              "As skills do kit claude-agents aplicadas sobre a base da V2: o que cada uma faz, onde roda e o que o ensaio já mostrou.",
              [("Kit", [skills]), ("Entradas", entradas), ("Fases da V3", fases), ("Achados", achados)], arestas,
              rodape="Relatório: fase_3_0_relatorio.html.")
    g.html(PASTA / "fase_3_0_grafo.html")
    g.excalidraw(PASTA / "fase_3_0_grafo.excalidraw")


if __name__ == "__main__":
    gerar_relatorio()
    gerar_grafo()
    for nome in ("fase_3_0_relatorio.html", "fase_3_0_grafo.html", "fase_3_0_grafo.excalidraw"):
        print(f"{nome}: {(PASTA / nome).stat().st_size / 1024:.0f} KB")
