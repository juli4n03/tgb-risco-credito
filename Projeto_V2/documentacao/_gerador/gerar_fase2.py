"""
Gera a documentação da Fase 2 a partir de `fase_2/dados_fase2.json`:

    fase_2/fase2_relatorio.html     relatório descritivo (todas as features)
    fase_2/fase2_grafo.html         grafo interativo
    fase_2/fase2_grafo.excalidraw   o mesmo grafo para o Excalidraw

    py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase2.py
    py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase2.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grafo import Aresta, Grafo, Grupo, No  # noqa: E402
from relatorio import (barras_horizontais, cartoes, compacto, e, escala_sequencial, heatmap, legenda,  # noqa: E402
                       mes, num, pagina, pct, tabela)

PASTA = Path(__file__).resolve().parents[1] / "fase_2"
D = json.loads((PASTA / "dados_fase2.json").read_text(encoding="utf-8"))
POP = 1_526_659

CONJ = {c["nome"]: c for c in D["conjuntos"]}
ORDEM = [c["nome"] for c in D["conjuntos"]]
RESUMO = {r["conjunto"]: r for r in D["resumo"]}
CORTE = {r["conjunto"]: r for r in D["corte"]}
PERFIL = defaultdict(list)
for p in D["perfil"]:
    PERFIL[p["conjunto"]].append(p)
DIC = {d["feature"]: d for d in D["dicionario"]}
CATS = defaultdict(list)
for c in D["categorias"]:
    CATS[c["feature"]].append(c)
EXEC = D["execucao"]
PIPE = D["pipeline"]
N_FEATURES = sum(1 for d in D["dicionario"] if d["tipo_feature"] != "flag")
MESES = [r["MONTH"] for r in D["cobertura"]]

SOBRE = {
    "static": "Dados do pedido atual e do relacionamento (static_0): valores tratados, datas viram dias desde.",
    "static_cb": "Bureau do pedido atual (static_cb_0), sem as 4 datas de consulta.",
    "pessoa": "Requerente (person_1, num_group1 = 0) + número de pessoas ligadas ao pedido.",
    "pessoa_detalhe": "Endereços, empregadores e contatos das pessoas (person_2), agregados por caso.",
    "pedidos": "Pedidos anteriores na instituição (applprev_1), âncora na data de criação do pedido.",
    "pedidos_detalhe": "Detalhes dos pedidos anteriores (applprev_2), herdando a data do pedido de origem.",
    "bureau_a": "Contratos do bureau A (credit_bureau_a_1), âncora = início do contrato ativo, senão do encerrado.",
    "bureau_a_pagamentos": "Histórico mensal de pagamentos do bureau A (credit_bureau_a_2), só meses encerrados antes da decisão.",
    "bureau_b": "Contratos do bureau B (credit_bureau_b_1), âncora na data do contrato.",
    "bureau_b_pagamentos": "Pagamentos do bureau B (credit_bureau_b_2), âncora na data do pagamento.",
    "fiscal_ac": "Registros fiscais dos provedores A e C unificados (mesma escala de valores, períodos complementares).",
    "fiscal_b": "Registros fiscais do provedor B (valores ~10x maiores; só existe em 2020).",
    "deposito": "Contas de depósito (deposit_1), âncora na abertura.",
    "cartao_debito": "Cartões de débito (debitcard_1), âncora na abertura.",
    "outros": "Saldos e movimentações (other_1); só existe em 2020, sem colunas aproveitáveis em DES.",
}


def ancora_txt(c):
    if c["tipo"] == "fiscal":
        return "data do registro (C: processamento; B: dedução; A: sem data)"
    if "ancora" in c:
        return f"<code>{c['ancora']}</code>"
    if "ancora_expr" in c:
        return f"<code>{e(c['ancora_expr'])}</code>" + (" (mês encerrado antes da decisão)" if c.get("ancora_fim_mes") else "")
    if "ancora_pai" in c:
        return f"herdada de <code>{c['ancora_pai']['fonte']}.{c['ancora_pai']['coluna']}</code>"
    return "sem âncora (cadastro)"


def instab(p):
    vals = [v for v in (p["pct_nulos_dev"], p["pct_nulos_oot_a"], p["pct_nulos_oot_b"]) if v is not None]
    return max(vals) - min(vals) if vals else None


# ===========================================================================
# Relatório
# ===========================================================================

def secao_resumo():
    ok = all(v["ok"] for v in D["validacao"])
    feitas = [v for v in D["validacao"] if v["checagem"] == "corte_temporal"]
    total_reg = sum(r["registros"] for r in D["corte"])
    desc = sum(r["descartados"] for r in D["corte"])
    b = D["base"]
    instaveis = [p for p in D["perfil"] if (instab(p) or 0) > 0.2 and not p["feature"].startswith("tem__")]
    h = cartoes([
        ("Conjuntos de features", str(len(ORDEM)), "materialized views em tcc_silver"),
        ("Features", num(N_FEATURES), f"+ {len(ORDEM)} flags de presença"),
        ("Base de modelagem", num(b["linhas"]), f"linhas · {num(b['maus'])} maus"),
        ("Registros avaliados", compacto(total_reg), "nas fontes de histórico"),
        ("Descartados pelo corte", compacto(desc), f"{pct(desc / total_reg, 2)} com data ≥ decisão"),
        ("Tempo do Job", f"{num(EXEC['duracao_min'], 1)} min", "contrato + pipeline + validação + perfil"),
    ])
    h += f"""<div class="caixa {'ok' if ok else ''}"><p><strong>{'Todas as validações passaram.' if ok else 'Há validações com falha.'}</strong>
Cada conjunto tem uma linha por <code>case_id</code>; a base tem {num(b['linhas'])} linhas e {num(b['maus'])} maus; nenhuma feature
<em>dias desde</em> é menor que 1 dia ({e(feitas[0]['detalhe'][:160]) if feitas else ''}).</p></div>
<h3>O que a Fase 2 entregou</h3>
<ul>
<li>Um <strong>pipeline declarativo</strong> (Lakeflow) com {len(ORDEM)} materialized views de features, a base de modelagem
<code>tcc_gold.base_features</code> e o dicionário <code>tcc_ml.dicionario_features</code>, orquestrado pelo Job
<code>tcc_v2_fase2</code> junto com o contrato, a validação e o perfil.</li>
<li>Features <strong>point-in-time</strong>: só eventos com data anterior à <code>date_decision</code>; janelas de 3, 6 e 12 meses;
registros sem data entram no histórico, mas não nas janelas.</li>
<li>Regras derivadas do perfil da Fase 1: datas de consulta descartadas, sentinelas como nulo, bureau A com âncora unificada,
registros fiscais A e C unificados, pares ano/mês do bureau A corrigidos.</li>
<li>Um <strong>contrato de colunas</strong> calculado só em DES (<code>tcc_ml.contrato_colunas</code>), que o pipeline lê.</li>
</ul>
<h3>Principais achados</h3>
<ol>
<li><strong>{pct(desc / total_reg, 2)} dos registros de histórico</strong> ({num(desc)}) tinham data igual ou posterior à decisão e
foram descartados; sem o corte, entrariam nas features (vazamento, DS-02). {num(CORTE['bureau_a_pagamentos']['descartados'])} deles
são meses de pagamento do bureau A que ainda não tinham terminado na data da decisão (há anos de pagamento até 2028, isto é, parcelas
futuras); em <code>fiscal_ac</code>, {pct(CORTE['fiscal_ac']['descartados'] / CORTE['fiscal_ac']['registros'], 1)} dos registros do
provedor C foram processados depois da decisão.</li>
<li><strong>A cobertura de <code>fiscal_ac</code> despenca no OOT_B</strong>: {pct(RESUMO['fiscal_ac']['cobertura_dev'], 1)} em 2019,
{pct(RESUMO['fiscal_ac']['cobertura_oot_a'], 1)} em jan–mar/2020 e {pct(RESUMO['fiscal_ac']['cobertura_oot_b'], 1)} em abr–out/2020,
porque o provedor A deixa de existir e o B (separado em <code>fiscal_b</code>) assume. O filtro de estabilidade da Fase 3 olha só 2019 e
não pega essa quebra: o CSI no holdout vai medi-la.</li>
<li><strong>{len(instaveis)} features têm cobertura que varia mais de 20 p.p. entre DEV, OOT_A e OOT_B</strong> — o "nulo
codifica a safra". A Fase 3 mede a estabilidade dentro de 2019 e o PSI no holdout.</li>
<li>Os conjuntos <code>fiscal_b</code> e <code>outros</code> só existem em 2020: entram na base com flag de presença, mas
nenhuma variável deles pode ser selecionada por um modelo ajustado em DES.</li>
</ol>"""
    return h


def secao_feito():
    t = {x["task"]: x["duracao_min"] for x in EXEC["tasks"]}
    linhas = [
        ("<code>contrato</code>", "Decide coluna a coluna (em DES) o que entra: metadado, constante, alta cardinalidade, top 5 categorias",
         "bronze + spine (DES)", "<code>tcc_ml.contrato_colunas</code>", t.get("contrato")),
        ("<code>features</code> (pipeline)", f"{len(ORDEM)} materialized views + base gold + dicionário",
         "bronze, spine, contrato", "<code>tcc_silver.features_*</code>, <code>tcc_gold.base_features</code>, <code>tcc_ml.dicionario_features</code>", t.get("features")),
        ("<code>validar_features</code>", "Grão, corte temporal, janelas encaixadas, features vazias",
         "silver + gold", "<code>tcc_relatorios.validacao_features</code>", t.get("validar_features")),
        ("<code>perfil_features</code>", "Estatísticas de todas as features, nulos por período, resumo por conjunto",
         "gold + dicionário", "<code>perfil_features</code>, <code>perfil_features_categorias</code>, <code>resumo_conjuntos</code>", t.get("perfil_features")),
    ]
    h = tabela(["Task", "O que faz", "Lê", "Grava", "Duração"],
               [(a, b, c, d_, f"{num(x, 1)} min" if x is not None else "—") for a, b, c, d_, x in linhas], numericas=[4])
    h += f"""<p class="sub">Execução de referência: run <code>{EXEC['run_id']}</code> em {EXEC['inicio'][:16].replace('T', ' ')} UTC,
{num(EXEC['duracao_min'], 1)} min no total.</p>
<h3>Decisões de engenharia</h3>
<table><tbody>
<tr><td><strong>Pipeline declarativo</strong></td><td>As features são <em>materialized views</em> declaradas em Python
(<code>@dp.materialized_view</code>); o Lakeflow resolve a ordem (silver antes da gold), paraleliza as views independentes,
registra linhas gravadas e expectations no log de eventos.</td></tr>
<tr><td><strong>Expectations</strong></td><td><code>case_id IS NOT NULL</code> em todas as views (falha o update) e
<code>particao IN ('DES','OOS','OOT')</code> na base gold.</td></tr>
<tr><td><strong>Um motor, várias fontes</strong></td><td><code>features_lib.py</code> monta as expressões a partir do contrato e da
configuração (<code>tcc_config.CONJUNTOS_FEATURES</code>); o pipeline só declara o grafo.</td></tr>
<tr><td><strong>Determinismo</strong></td><td>Nada de <code>first()</code> ou moda com empate: o "valor mais recente" usa
<code>max_by</code> pela âncora; contagens por categoria usam as 5 categorias mais frequentes em DES.</td></tr>
<tr><td><strong>Limite da Free Edition</strong></td><td>O compute serverless gratuito tem cota: a primeira tentativa do pipeline
esperou o notebook do contrato liberar recursos. O pipeline tem 2 novas tentativas automáticas.</td></tr>
</tbody></table>"""
    return h


def secao_regras():
    r = D["regras"]
    linhas = []
    for n in ORDEM:
        c, k = CONJ[n], CORTE[n]
        linhas.append((f"<code>{n}</code>", c["tipo"], ", ".join(f"<code>{f}</code>" for f in c["fontes"]), ancora_txt(c),
                       num(k["registros"]), pct(k["sem_ancora"] / k["registros"], 1) if k["registros"] else "—",
                       num(k["descartados"]), pct(k["descartados"] / k["registros"], 2) if k["registros"] else "—"))
    com = [n for n in ORDEM if CORTE[n]["descartados"]]
    graf = barras_horizontais(com, [CORTE[n]["descartados"] / CORTE[n]["registros"] for n in com],
                              "Registros descartados pelo corte temporal", fmt=lambda v: pct(v, 2))
    meta = "; ".join(f"<code>{f}</code>: " + ", ".join(f"<code>{c}</code>" for c in cs) for f, cs in r["metadado"].items())
    plan = "; ".join(f"<code>{f}</code>: " + ", ".join(f"<code>{c}</code>" for c in cs) for f, cs in r["planejadas"].items())
    return f"""<p>Cada registro de histórico tem uma <strong>âncora</strong> (a data do evento). Registro com âncora igual ou posterior à
<code>date_decision</code> sai antes da agregação; registro sem âncora fica no histórico, mas fora das janelas. Além disso, toda
coluna de data de evento com valor ≥ decisão vira nulo, e as datas planejadas viram "dias até".</p>
{tabela(["Conjunto", "Tipo", "Fontes", "Âncora", "Registros", "Sem âncora", "Descartados", "% descartado"], linhas,
        numericas=[4, 5, 6, 7], classe="compacta")}
<div class="figura"><h4>Percentual de registros descartados pelo corte temporal</h4>
<p class="sub">Só os conjuntos com algum descarte.</p>{graf}</div>
<h3>Regras de limpeza</h3>
<table><tbody>
<tr><td><strong>Desconhecido</strong></td><td><code>{r['desconhecido']}</code> → nulo em todas as categóricas.</td></tr>
<tr><td><strong>Datas válidas</strong></td><td>fora de {r['datas_validas'][0]} a {r['datas_validas'][1]} → nulo (sentinelas 1900 e 2098).</td></tr>
<tr><td><strong>Datas de consulta (descartadas)</strong></td><td>{meta}</td></tr>
<tr><td><strong>Datas planejadas (dias até)</strong></td><td>{plan}</td></tr>
<tr><td><strong>Janelas</strong></td><td>{', '.join(f'{j} meses' for j in r['janelas'])} antes da decisão: contagem de registros, soma
das colunas de valor (sufixo A) e máximo das de atraso (sufixo P).</td></tr>
<tr><td><strong>Categóricas</strong></td><td>contagem de distintos; contagem das {r['top_categorias']} mais frequentes em DES; valor do
registro mais recente. Acima de {r['limite_alta_card']} distintos em DES, só a contagem de distintos.</td></tr>
</tbody></table>"""


def secao_contrato():
    cont = Counter((c["fonte"], c["acao"], c["motivo"] or "") for c in D["contrato"])
    fontes = sorted({c["fonte"] for c in D["contrato"]})
    linhas = []
    for f in fontes:
        tot = sum(v for (ff, _, _), v in cont.items() if ff == f)
        linhas.append((f"<code>{f}</code>", str(tot), str(cont.get((f, "manter", ""), 0)),
                       str(cont.get((f, "manter", "alta_cardinalidade"), 0)), str(cont.get((f, "descartar", "metadado"), 0)),
                       str(cont.get((f, "descartar", "constante_des"), 0))))
    descartadas = [c for c in D["contrato"] if c["acao"] == "descartar"]
    return f"""<p>O contrato (<code>tcc_ml.contrato_colunas</code>) é calculado <strong>só em DES</strong> e decide como cada coluna
da bronze entra nas features. Ele é a única fonte das regras por coluna: o pipeline o lê na montagem do grafo.</p>
{tabela(["Fonte", "Colunas", "Mantidas", "Só distintos (alta cardinalidade)", "Metadado", "Constante em DES"], linhas,
        numericas=[1, 2, 3, 4, 5], classe="compacta")}
<details><summary>Colunas descartadas ({len(descartadas)})</summary><div>
{tabela(["Fonte", "Coluna", "Papel", "Motivo", "Distintos em DES", "% nulos em DES"],
        [(f"<code>{c['fonte']}</code>", f"<code>{c['coluna']}</code>", c["papel"], c["motivo"], num(c["n_distintos_des"]),
          pct(c["pct_nulos_des"], 1)) for c in descartadas], numericas=[4, 5], classe="compacta")}</div></details>"""


def secao_conjuntos():
    linhas = []
    for n in ORDEM:
        r = RESUMO[n]
        razao = (r["taxa_maus_des_com"] / r["taxa_maus_des_sem"]) if r["taxa_maus_des_com"] and r["taxa_maus_des_sem"] else None
        linhas.append((f"<code>{n}</code>", CONJ[n]["prefixo"], str(r["n_features"]), pct(r["cobertura"], 1),
                       pct(r["cobertura_dev"], 1), pct(r["cobertura_oot_a"], 1), pct(r["cobertura_oot_b"], 1),
                       pct(r["taxa_maus_des_com"], 2), pct(r["taxa_maus_des_sem"], 2), num(razao, 2) + "×" if razao else "—"))
    hm = heatmap(ORDEM, MESES, lambda i, j: D["cobertura"][j][f"tem__{ORDEM[i]}"], "Cobertura por conjunto e safra",
                 rotulo_col=lambda m: mes(m), marcas_col={MESES.index(202001): "OOT"})
    return f"""<p>Um conjunto = uma materialized view <code>tcc_silver.features_&lt;conjunto&gt;</code>, com o prefixo nas colunas.
Cobertura = % dos casos com pelo menos um registro no conjunto. A taxa de maus por presença é descritiva e só usa DES.</p>
{tabela(["Conjunto", "Prefixo", "Features", "Cobertura", "DEV", "OOT_A", "OOT_B", "Maus em DES com registro", "sem registro", "Razão"],
        linhas, numericas=[2, 3, 4, 5, 6, 7, 8, 9], classe="compacta")}
<div class="figura"><h4>Cobertura por conjunto e safra</h4>
<p class="sub">Escala de 0% (claro) a 100% (escuro); a linha marca o início do OOT.</p>{escala_sequencial()}{hm}</div>
<h3>O que é cada conjunto</h3>
{tabela(["Conjunto", "Tipo", "Âncora", "Conteúdo"], [(f"<code>{n}</code>", CONJ[n]["tipo"], ancora_txt(CONJ[n]), SOBRE[n]) for n in ORDEM])}"""


def secao_estabilidade():
    ps = [p for p in D["perfil"] if not p["feature"].startswith("tem__")]
    faixas = [("até 5 p.p.", 0, .05), ("5–10 p.p.", .05, .10), ("10–20 p.p.", .10, .20), ("20–50 p.p.", .20, .50), ("> 50 p.p.", .50, 2)]
    cont = Counter()
    for p in ps:
        v = instab(p)
        for nome, a, b in faixas:
            if v is not None and a <= v < b:
                cont[nome] += 1
    piores = sorted(ps, key=lambda p: -(instab(p) or 0))[:40]
    return f"""<p>Diferença entre o maior e o menor percentual de nulos da feature nos três períodos (DEV = 2019, OOT_A, OOT_B). Uma
feature cuja cobertura muda com o tempo pode virar um marcador de safra no modelo: a Fase 3 filtra pela estabilidade
<strong>dentro de 2019</strong> (sem olhar o OOT) e mede o PSI no holdout.</p>
{tabela(["Variação da cobertura entre períodos", "Features"], [(n, num(cont[n])) for n, _, _ in faixas], numericas=[1])}
<details><summary>As 40 features com maior variação de cobertura</summary><div>
{tabela(["Feature", "Conjunto", "% nulos DEV", "OOT_A", "OOT_B", "Variação"],
        [(f"<code>{p['feature']}</code>", p["conjunto"], pct(p["pct_nulos_dev"], 1), pct(p["pct_nulos_oot_a"], 1),
          pct(p["pct_nulos_oot_b"], 1), pct(instab(p), 1)) for p in piores], numericas=[2, 3, 4, 5], classe="compacta")}</div></details>"""


def secao_validacao():
    linhas = [(f"<code>{v['checagem']}</code>", f"<code>{v['conjunto']}</code>", "ok" if v["ok"] else "<strong>falha</strong>", e(v["detalhe"][:300]))
              for v in D["validacao"]]
    fl = [f for f in PIPE.get("fluxos", []) if f.get("linhas") is not None]
    exp = []
    for f in fl:
        for x in f.get("expectations") or []:
            exp.append((f"<code>{f['dataset'].split('.')[-1]}</code>", x.get("name"), num(x.get("passed_records")), num(x.get("failed_records"))))
    return f"""{tabela(["Checagem", "Escopo", "Resultado", "Detalhe"], linhas, classe="compacta")}
<h3>Log do pipeline (última atualização)</h3>
<p class="sub">Atualização <code>{PIPE.get('update_id')}</code>. Linhas gravadas por dataset e resultado das expectations, lidos do
log de eventos do Lakeflow.</p>
{tabela(["Dataset", "Linhas gravadas"], [(f"<code>{f['dataset'].split('.')[-1]}</code>", num(f.get('linhas'))) for f in fl], numericas=[1], classe="compacta")}
{tabela(["Dataset", "Expectation", "Registros aprovados", "Reprovados"], exp, numericas=[2, 3], classe="compacta") if exp else ''}"""


def resumo_feature(p):
    if p["tipo"] == "string":
        top = CATS.get(p["feature"], [])[:5]
        return " · ".join(f"<code>{e(t['valor'])}</code> {pct(t['pct'], 1)}" for t in top) or "—"
    return (f"p01 {compacto(p['p01'])} · p25 {compacto(p['p25'])} · <strong>med {compacto(p['p50'])}</strong> · "
            f"p75 {compacto(p['p75'])} · p99 {compacto(p['p99'])}<br><span class='sub'>média {compacto(p['media'])} · "
            f"dp {compacto(p['desvio'])} · mín {compacto(p['minimo'])} · máx {compacto(p['maximo'])} · zeros {pct(p['pct_zeros'], 1)}</span>")


def secao_dicionario():
    blocos = []
    for n in ORDEM:
        ps = sorted(PERFIL[n], key=lambda p: p["feature"])
        linhas = []
        for p in ps:
            d_ = DIC.get(p["feature"], {})
            origem = f"<code>{d_.get('coluna_origem')}</code>" if d_.get("coluna_origem") else ""
            linhas.append((f"<code>{p['feature']}</code>", f"{origem} {e(d_.get('estatistica') or '')}"
                           + (f" · {d_['janela']}" if d_.get("janela") else "")
                           + (f"<br><span class='sub'>{e(d_.get('descricao') or '')}</span>" if d_.get("descricao") else ""),
                           pct(p["pct_nulos"], 1), pct(p["pct_nulos_dev"], 1), pct(p["pct_nulos_oot_a"], 1), pct(p["pct_nulos_oot_b"], 1),
                           num(p["distintos_aprox"]), resumo_feature(p)))
        r = RESUMO[n]
        blocos.append(f"""<details><summary><code>{n}</code> · {len(ps)} colunas · cobertura {pct(r['cobertura'], 1)}</summary><div>
<p class="sub">{SOBRE[n]}</p>
{tabela(["Feature", "Origem · estatística · janela", "% nulos", "DEV", "OOT_A", "OOT_B", "Distintos", "Distribuição"], linhas,
        numericas=[2, 3, 4, 5, 6], classe="compacta", busca=True, id_=f"f2-{n}")}</div></details>""")
    return f"""<p>Todas as {num(len(D['perfil']))} colunas de <code>tcc_gold.base_features</code> (features + flags), com a origem
(coluna da bronze, estatística, janela), a descrição do dicionário do Kaggle e as estatísticas descritivas. % de nulos na população
toda e por período; quantis por <code>percentile_approx</code> (acurácia 10.000); distintos aproximados (HyperLogLog).</p>
{''.join(blocos)}"""


def secao_fase3():
    return """<table><tbody>
<tr><td><strong>Funil em DES</strong></td><td>Cobertura ≥ 5% em DES; estabilidade da cobertura entre 2019-S1 e 2019-S2; IV por decis
≥ 0,02; binning ótimo (optbinning) nas 250 melhores; PSI dentro de 2019 ≤ 0,10; correlação de WoE ≤ 0,70.</td></tr>
<tr><td><strong>Fontes só em 2020</strong></td><td><code>fiscal_b</code> e <code>outros</code> têm cobertura zero em DES e caem na
primeira etapa do funil.</td></tr>
<tr><td><strong>Categóricas de "valor recente"</strong></td><td>Entram no binning categórico (categorias com menos de 1% vão para um
grupo "outros").</td></tr>
<tr><td><strong>Modelos</strong></td><td>Scorecard (logística sobre WoE, interpretável, objetivo do TCC) como champion; XGBoost como
challenger, comparados no holdout (OOT_A e OOT_B).</td></tr>
</tbody></table>"""


def secao_reproduzir():
    return """<pre><code>databricks bundle deploy -t dev -p DEFAULT
databricks bundle run tcc_v2_fase2 -t dev -p DEFAULT                          # contrato + pipeline + validação + perfil
databricks bundle run tcc_v2_fase2_features -t dev -p DEFAULT --validate-only # só analisa o grafo do pipeline

py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase2.py
py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase2.py</code></pre>"""


def gerar_relatorio():
    secoes = [
        ("resumo", "1. Resumo", secao_resumo()),
        ("feito", "2. O que foi feito", secao_feito()),
        ("regras", "3. Corte temporal e regras de limpeza", secao_regras()),
        ("contrato", "4. Contrato de colunas (DES)", secao_contrato()),
        ("conjuntos", "5. Conjuntos de features e cobertura", secao_conjuntos()),
        ("estabilidade", "6. Estabilidade da cobertura entre períodos", secao_estabilidade()),
        ("validacao", "7. Validação e log do pipeline", secao_validacao()),
        ("dicionario", "8. Dicionário descritivo de todas as features", secao_dicionario()),
        ("fase3", "9. Implicações para a Fase 3", secao_fase3()),
        ("reproduzir", "10. Como reproduzir", secao_reproduzir()),
    ]
    sub = (f"TCC V2 — features point-in-time no Databricks (pipeline declarativo). Dados extraídos em {D['gerado_em'][:10]}; "
           f"Job executado em {EXEC['inicio'][:10]}.")
    (PASTA / "fase2_relatorio.html").write_text(pagina("Relatório da Fase 2: features point-in-time", sub, secoes), encoding="utf-8")


# ===========================================================================
# Grafo
# ===========================================================================

def gerar_grafo():
    t = {x["task"]: x["duracao_min"] for x in EXEC["tasks"]}
    b = D["base"]
    bronze = No("bronze", "workspace.tcc_bronze", ["17 tabelas (Fase 1)"], "bronze", "<p>Fontes do Kaggle com datas em DATE.</p>")
    spine = No("spine", "tcc_silver.spine", [f"{num(POP)} casos · partição"], "silver", "<p>Fornece <code>date_decision</code> e a partição.</p>")
    config = No("config", "tcc_config.py", ["CONJUNTOS_FEATURES", "metadados, datas planejadas"], "config",
                "<p>Define os 15 conjuntos (tipo, fonte, âncora, prefixo), as datas de consulta descartadas, as datas planejadas, as janelas e os limites.</p>")
    lib = No("lib", "features_lib.py", ["motor point-in-time", "limpar → cortar → agregar"], "config",
             "<p>Lê a fonte, aplica as sentinelas, junta a <code>date_decision</code>, define a âncora, descarta registros ≥ decisão, "
             "anula datas ≥ decisão e monta as agregações (histórico, janelas, categorias, datas).</p>")
    contrato_t = No("contrato_t", "05_contrato_features", [f"só DES · {num(t.get('contrato'), 1)} min"], "task",
                    "<p>Distintos, nulos e top 5 categorias de cada coluna em DES; decide manter/descartar.</p>")
    pipe_t = No("pipe_t", "pipeline tcc_v2_fase2_features", [f"{len(ORDEM)} views + gold · {num(t.get('features'), 1)} min"], "pipeline",
                "<p>Lakeflow Declarative Pipeline, serverless. Expectations <code>case_id IS NOT NULL</code> e partição válida.</p>")
    valid_t = No("valid_t", "06_validar_features", [f"grão, corte, janelas · {num(t.get('validar_features'), 1)} min"], "task",
                 "<p>Falha o Job se alguma checagem não passar, depois de gravar o resultado.</p>")
    perfil_t = No("perfil_t", "07_perfil_features", [f"{num(len(D['perfil']))} colunas · {num(t.get('perfil_features'), 1)} min"], "task",
                  "<p>Estatísticas, nulos por período e resumo por conjunto.</p>")
    nos_conj = []
    for n in ORDEM:
        r, k = RESUMO[n], CORTE[n]
        nos_conj.append(No(f"c_{n}", f"features_{n}", [f"{r['n_features']} features · cob. {pct(r['cobertura'], 0)}"], "silver",
                           f"<p>{SOBRE[n]}</p><p>Âncora: {ancora_txt(CONJ[n])}. Registros: {num(k['registros'])}; descartados pelo corte: "
                           f"{num(k['descartados'])}.</p>"))
    grupo = Grupo("silver", f"tcc_silver · {len(ORDEM)} materialized views", nos_conj, "silver",
                  "<p>Uma linha por <code>case_id</code> em cada view; prefixo do conjunto em todas as colunas.</p>")
    gold = No("gold", "tcc_gold.base_features", [f"{num(b['linhas'])} linhas", f"{N_FEATURES} features + {len(ORDEM)} flags"], "gold",
              "<p>Spine com LEFT JOIN de todos os conjuntos e as flags <code>tem__&lt;conjunto&gt;</code>.</p>")
    dic = No("dic", "tcc_ml.dicionario_features", [f"{len(D['dicionario'])} linhas"], "relatorio", "<p>Origem, estatística e janela de cada feature.</p>")
    contrato = No("contrato", "tcc_ml.contrato_colunas", [f"{len(D['contrato'])} colunas"], "relatorio", "<p>Decisão por coluna da bronze.</p>")
    valid = No("valid", "validacao_features", [f"{len(D['validacao'])} checagens"], "relatorio", "<p>Resultado das checagens.</p>")
    perf = No("perf", "perfil_features + resumo", ["nulos por período"], "relatorio", "<p>Base deste relatório.</p>")
    desc = sum(r["descartados"] for r in D["corte"])
    total = sum(r["registros"] for r in D["corte"])
    r1 = No("r1", "Corte temporal aplicado", [f"{compacto(desc)} registros descartados", f"{pct(desc / total, 2)} do histórico"], "resultado",
            "<p>Nenhuma feature <em>dias desde</em> abaixo de 1 dia.</p>")
    r2 = No("r2", "Grão garantido", ["1 linha por case_id", f"{num(b['maus'])} maus"], "resultado", "<p>Validado em cada view e na base.</p>")
    a1 = No("a1", "Cobertura muda com a safra", ["fiscal, bureau A, pessoa_detalhe"], "alerta",
            "<p>Ver a seção 6 do relatório: filtrada na Fase 3 por estabilidade dentro de 2019.</p>")
    a2 = No("a2", "Fontes só em 2020", ["fiscal_b, outros"], "alerta", "<p>Sem casos em DES: não entram no modelo.</p>")
    colunas = [
        ("Entradas", [bronze, spine, config, lib]),
        ("Job tcc_v2_fase2", [contrato_t, pipe_t, valid_t, perfil_t]),
        ("Pipeline: silver", [grupo]),
        ("Gold, ML e relatórios", [gold, dic, contrato, valid, perf]),
        ("Resultados", [r1, r2, a1, a2]),
    ]
    arestas = [
        Aresta("contrato_t", "pipe_t", "dep"), Aresta("pipe_t", "valid_t", "dep"), Aresta("valid_t", "perfil_t", "dep"),
        Aresta("bronze", "contrato_t"), Aresta("spine", "contrato_t", rotulo="DES"), Aresta("contrato_t", "contrato"),
        Aresta("contrato", "pipe_t", rotulo="regras"), Aresta("config", "pipe_t"), Aresta("lib", "pipe_t"),
        Aresta("bronze", "pipe_t"), Aresta("spine", "pipe_t"), Aresta("pipe_t", "silver", rotulo="materializa"),
        Aresta("silver", "gold"), Aresta("pipe_t", "dic"), Aresta("gold", "valid_t"), Aresta("valid_t", "valid"),
        Aresta("gold", "perfil_t"), Aresta("perfil_t", "perf"),
        Aresta("valid", "r1"), Aresta("valid", "r2"), Aresta("perf", "a1"), Aresta("perf", "a2"),
    ]
    g = Grafo("Fase 2 — features point-in-time", f"Contrato em DES → pipeline declarativo com {len(ORDEM)} materialized views → base de "
              f"modelagem com {N_FEATURES} features → validação e perfil. Job serverless de {num(EXEC['duracao_min'], 1)} min.",
              colunas, arestas, rodape=f"Números da execução {EXEC['run_id']} ({EXEC['inicio'][:10]}). Relatório: fase2_relatorio.html.")
    g.html(PASTA / "fase2_grafo.html")
    g.excalidraw(PASTA / "fase2_grafo.excalidraw")


if __name__ == "__main__":
    gerar_relatorio()
    gerar_grafo()
    for nome in ("fase2_relatorio.html", "fase2_grafo.html", "fase2_grafo.excalidraw"):
        print(f"{nome}: {(PASTA / nome).stat().st_size / 1024:.0f} KB")
