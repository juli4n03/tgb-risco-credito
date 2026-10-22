"""
Gera a documentação da Fase 1 a partir de `fase_1/dados_fase1.json`:

    fase_1/fase1_relatorio.html     relatório descritivo (todas as tabelas e variáveis)
    fase_1/fase1_grafo.html         grafo interativo do que foi feito
    fase_1/fase1_grafo.excalidraw   o mesmo grafo para o Excalidraw

    py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase1.py   # baixa os dados (precisa do workspace)
    py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase1.py      # gera os arquivos (offline)
"""

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grafo import Aresta, Grafo, Grupo, No  # noqa: E402
from relatorio import (barras_empilhadas, barras_horizontais, cartoes, compacto, e, escala_sequencial,  # noqa: E402
                       heatmap, legenda, linha, mes, num, pagina, pct, tabela)

PASTA = Path(__file__).resolve().parents[1] / "fase_1"
D = json.loads((PASTA / "dados_fase1.json").read_text(encoding="utf-8"))

POP = 1_526_659
CODIGO_DESCONHECIDO = "a55475b1"   # valor codificado que o Kaggle usa como "sem informação"

FONTES = D["fontes"]
POR_FONTE = {f["fonte"]: f for f in FONTES}
INV = {i["fonte"]: i for i in D["inventario"]}
COLS = defaultdict(list)
for c in D["colunas"]:
    COLS[c["fonte"]].append(c)
CATS = defaultdict(list)
for c in D["categorias"]:
    CATS[(c["fonte"], c["coluna"])].append(c)
COB = defaultdict(dict)
for c in D["cobertura"]:
    COB[c["fonte"]][c["MONTH"]] = c
MESES = sorted({c["MONTH"] for c in D["cobertura"]})
ORDEM_FONTES = [f["fonte"] for f in FONTES]
EXEC = D["execucao_ingestao"]
EXEC_PERFIL = D["execucao_perfil"]

# Descrição de cada fonte (Kaggle Home Credit; depth 0 = 1 linha por caso, 1 e 2 = histórico)
SOBRE = {
    "train_base": ("0", "Base: caso, data da decisão, safra (MONTH), semana (WEEK_NUM) e target."),
    "static_0": ("0", "Dados internos do pedido atual e do relacionamento (1 linha por caso)."),
    "static_cb_0": ("0", "Dados de bureau de crédito do pedido atual (1 linha por caso)."),
    "applprev_1": ("1", "Pedidos anteriores do cliente na instituição (1 linha por pedido)."),
    "applprev_2": ("2", "Detalhe dos pedidos anteriores: contatos, status de cobrança (1 linha por item)."),
    "person_1": ("1", "Pessoas ligadas ao pedido: requerente (num_group1 = 0) e relacionados."),
    "person_2": ("2", "Endereços e empregadores das pessoas ligadas ao pedido."),
    "credit_bureau_a_1": ("1", "Bureau A: contratos ativos e encerrados (1 linha por contrato)."),
    "credit_bureau_a_2": ("2", "Bureau A: histórico mensal de pagamentos e garantias dos contratos."),
    "credit_bureau_b_1": ("1", "Bureau B: contratos (1 linha por contrato)."),
    "credit_bureau_b_2": ("2", "Bureau B: histórico de pagamentos dos contratos."),
    "tax_registry_a_1": ("1", "Registro fiscal, provedor A: deduções/pagamentos de impostos."),
    "tax_registry_b_1": ("1", "Registro fiscal, provedor B: deduções de impostos."),
    "tax_registry_c_1": ("1", "Registro fiscal, provedor C: pagamentos processados."),
    "deposit_1": ("1", "Contas de depósito do cliente."),
    "debitcard_1": ("1", "Cartões de débito do cliente."),
    "other_1": ("1", "Outros saldos e movimentações (depósitos, débitos)."),
}


def fmt_data(s):
    return datetime.strptime(s, "%Y-%m-%d").strftime("%d/%m/%Y") if s else "—"


# ===========================================================================
# Análises derivadas (usadas no relatório e no grafo)
# ===========================================================================

def classificar_data(r):
    """Natureza de uma coluna de data pela posição em relação à date_decision."""
    if r["pct_depois"] is not None and r["pct_depois"] > 0.95 and (r["dias_max"] or 0) <= 14:
        return "consulta", "Data da consulta/registro (metadado): sempre 0 a 14 dias depois da decisão"
    if r["pct_depois"] and r["pct_depois"] > 0.5 and (r["dias_p99"] or 0) > 100:
        return "planejada", "Data planejada/futura (ex.: fim previsto de contrato)"
    if r["pct_depois"] and r["pct_depois"] > 0.01:
        return "mista", "Evento com parte dos registros após a decisão"
    return "passado", "Evento passado (≤ 1% após a decisão)"


DATAS = []
for r in D["datas_decisao"]:
    classe, texto = classificar_data(r)
    DATAS.append({**r, "classe": classe, "classe_texto": texto})
CONSULTA = [r for r in DATAS if r["classe"] == "consulta"]
MISTAS = [r for r in DATAS if r["classe"] == "mista"]


def faixa_nulos(p):
    if p == 0:
        return 0
    if p < 0.05:
        return 1
    if p < 0.5:
        return 2
    if p < 0.95:
        return 3
    return 4


FAIXAS = ["0%", "< 5%", "5–50%", "50–95%", "≥ 95%"]
NULOS = {}
for f in ORDEM_FONTES:
    cont = [0] * 5
    for c in COLS[f]:
        if c["papel"] != "chave":
            cont[faixa_nulos(c["pct_nulos"])] += 1
    NULOS[f] = cont

CONSTANTES = [c for c in D["colunas"] if c["papel"] != "chave" and (c["distintos_aprox"] or 0) <= 1]
SENTINELAS_DATA = [c for c in D["colunas"] if c["papel"] == "data" and (
    (c["data_min"] or "9") < "1901-01-01" or (c["data_max"] or "0") > "2050-01-01")]
EXTREMOS = [c for c in D["colunas"] if c["papel"] == "numerica" and c["maximo"] is not None and c["p99"] is not None
            and c["maximo"] > 100 * max(abs(c["p99"]), 1)]
ALTA_CARD = [c for c in D["colunas"] if c["papel"] == "categorica" and (c["distintos_aprox"] or 0) > 1000]
COM_DESCONHECIDO = [c for c in D["categorias"] if c["valor"] == CODIGO_DESCONHECIDO]
SO_OOT = [f for f in ORDEM_FONTES if POR_FONTE[f]["taxa_maus_des_com_registro"] is None]


def cobertura_periodo(f, inicio, fim):
    casos = sum(COB[f][m]["casos_safra"] for m in MESES if inicio <= m <= fim)
    com = sum(COB[f][m]["casos_com_registro"] for m in MESES if inicio <= m <= fim)
    return com / casos if casos else None


VARIACAO = []
for f in ORDEM_FONTES:
    v = [COB[f][m]["pct_cobertura"] for m in MESES]
    VARIACAO.append((f, min(v), max(v), cobertura_periodo(f, 201901, 201912), cobertura_periodo(f, 202001, 202010)))

COMENTADAS = sum(i["colunas_comentadas"] for i in D["inventario"])
MAX14 = sum(1 for r in DATAS if r["dias_max"] is not None and 0 < r["dias_max"] <= 14)
TOTAL_LINHAS = sum(f["linhas"] for f in FONTES)
TOTAL_COLUNAS = sum(f["colunas"] for f in FONTES)
VOL = defaultdict(lambda: {"casos": 0, "maus": 0})
for v in D["volumetria"]:
    VOL[v["particao"]]["casos"] += v["casos"]
    VOL[v["particao"]]["maus"] += v["maus"]
VOL_PER = defaultdict(lambda: {"casos": 0, "maus": 0})
for v in D["volumetria"]:
    VOL_PER[v["periodo"]]["casos"] += v["casos"]
    VOL_PER[v["periodo"]]["maus"] += v["maus"]
MAUS = sum(v["maus"] for v in VOL.values())


# ===========================================================================
# Relatório
# ===========================================================================

def secao_resumo():
    bronze_ok = all(not i["problemas"] for i in D["inventario"])
    h = cartoes([
        ("Fontes na bronze", "17", "uma tabela gerenciada por fonte"),
        ("Linhas na bronze", compacto(TOTAL_LINHAS), f"{num(TOTAL_LINHAS)} linhas"),
        ("Variáveis", num(TOTAL_COLUNAS), "colunas, com chaves; 465 com descrição"),
        ("População (spine)", num(POP), "1 linha por case_id"),
        ("Maus", num(MAUS), f"taxa de {pct(MAUS / POP, 2)}"),
        ("Tempo do Job", f"{num(EXEC['duracao_min'], 1)} min", "serverless, ponta a ponta"),
    ])
    h += f"""
<div class="caixa {'ok' if bronze_ok else ''}"><p><strong>{'Bronze validada.' if bronze_ok else 'Bronze com problemas.'}</strong>
As 17 tabelas têm o mesmo número de linhas do parquet de origem, nenhuma data foi perdida na conversão para
<code>DATE</code> e a <code>train_base</code> tem {num(POP)} casos únicos e {num(MAUS)} maus.</p></div>
<h3>O que a Fase 1 entregou</h3>
<ul>
<li>As 17 fontes do Kaggle viraram tabelas gerenciadas no Unity Catalog (<code>workspace.tcc_bronze</code>),
com as colunas de data como <code>DATE</code>, a descrição oficial como comentário de coluna e liquid clustering
por <code>case_id</code> nas quatro maiores.</li>
<li>A população do TCC virou uma tabela (<code>tcc_silver.spine</code>) com uma linha por caso e a partição
DES/OOS/OOT gravada antes de qualquer etapa que use o target. O desenho é determinístico (hash) e estratificado.</li>
<li>Tudo roda como um Job versionado em bundle: {num(EXEC['duracao_min'], 1)} min de ponta a ponta, mais
{num(EXEC_PERFIL['duracao_min'], 1)} min do perfil descritivo.</li>
</ul>
<h3>Principais achados descritivos</h3>
<ol>
<li><strong>As três fontes de registro fiscal cobrem períodos diferentes</strong>:
<code>tax_registry_c</code> só existe de jan a out/2019, <code>tax_registry_a</code> de ago/2019 a abr/2020 e
<code>tax_registry_b</code> só a partir de mar/2020. Usadas como estão, a ausência de registro codifica a safra.
<code>tax_registry_b</code> e <code>other_1</code> não têm nenhum caso em DES.</li>
<li><strong>{len(CONSULTA)} colunas de data são datas de consulta, não de evento</strong>: ficam sempre de 0 a 14
dias depois da decisão (ex.: <code>recorddate_4527225D</code>, <code>responsedate_*</code>). Não servem de âncora
temporal para as janelas da Fase 2.</li>
<li><strong>Em {MAX14} das {len(DATAS)} colunas de data, o maior valor após a decisão fica entre +1 e +14 dias</strong>,
inclusive em eventos passados (ex.: <code>creationdate_885D</code>, 2,2% após a decisão, máximo +14). Isso indica um
deslocamento sistemático de até duas semanas entre as datas da base e a <code>date_decision</code>.</li>
<li><strong>A cobertura das fontes muda ao longo das safras</strong>: o bureau A cobre 55% dos casos em jan/2019 e 97%
em out/2020; <code>person_2</code> cai de 100% para 46%. Variáveis dessas fontes precisam de análise de estabilidade.</li>
<li><strong>Há valores sentinela e códigos de "desconhecido"</strong>: datas em 1900 e 2098, atrasos de até
657 mil dias e o código <code>{CODIGO_DESCONHECIDO}</code>, que é o valor mais frequente de
{len({(c['fonte'], c['coluna']) for c in COM_DESCONHECIDO})} colunas categóricas.</li>
<li><strong>O bureau A mistura contratos ativos e encerrados na mesma linha</strong>, e as descrições do dicionário para as datas
de início não batem com o dado. A âncora usada na etapa 01 da V2 (<code>dateofcredstart_181D</code>) só existe nos encerrados.</li>
<li><strong>A simples presença na fonte já separa risco em DES</strong>: com registro no bureau B, a taxa de maus é de
{pct(POR_FONTE['credit_bureau_b_1']['taxa_maus_des_com_registro'], 1)}, contra
{pct(POR_FONTE['credit_bureau_b_1']['taxa_maus_des_sem_registro'], 1)} sem registro.</li>
</ol>
"""
    return h


def secao_feito():
    tarefas = {t["task"]: t["duracao_min"] for t in EXEC["tasks"]}
    tarefas["perfil_bronze"] = EXEC_PERFIL["duracao_min"]
    linhas_ = [
        ("<code>preparar</code>", "Cria os 5 schemas <code>workspace.tcc_*</code> e publica a lista de fontes como <em>task value</em>",
         "<code>tcc_config.FONTES</code>", "schemas", tarefas.get("preparar")),
        ("<code>ingestao</code> (<code>for_each</code> × 17, 4 em paralelo)", "Lê o parquet, converte as datas, grava a bronze com comentários e clustering",
         "Volume <code>00_dados/v2_projeto</code>", "<code>tcc_bronze.&lt;fonte&gt;</code>", tarefas.get("ingestao")),
        ("<code>validar_bronze</code>", "Compara linhas e datas não nulas com a origem; confere a população",
         "parquet + bronze", "<code>tcc_relatorios.inventario_bronze</code>", tarefas.get("validar_bronze")),
        ("<code>spine</code>", "Uma linha por caso + partição DES/OOS/OOT por hash; volumetria por safra",
         "<code>tcc_bronze.train_base</code>", "<code>tcc_silver.spine</code>, <code>volumetria_particao</code>", tarefas.get("spine")),
        ("<code>perfil_bronze</code>", "Perfil descritivo de todas as tabelas e variáveis (este relatório)",
         "bronze + spine", "5 tabelas <code>perfil_*</code> / <code>cobertura_*</code>", tarefas.get("perfil_bronze")),
    ]
    h = "<p>A Fase 1 é um <strong>Lakeflow Job</strong> serverless com cinco tasks, definido em bundle "
    h += "(<code>databricks.yml</code> + <code>resources/tcc_v2_fase1.job.yml</code>). Cada task é um notebook em "
    h += "<code>Projeto_V2/pipeline/</code>; todos leem a configuração de <code>tcc_config.py</code>.</p>"
    h += tabela(["Task", "O que faz", "Lê", "Grava", "Duração"],
                [(a, b, c, d_, f"{num(t, 1)} min" if t is not None else "—") for a, b, c, d_, t in linhas_],
                numericas=[4])
    h += f"""<p class="sub">Execução de referência: run <code>{EXEC['run_id']}</code> em {EXEC['inicio'][:16].replace('T', ' ')} UTC
({num(EXEC['duracao_min'], 1)} min) e run <code>{EXEC_PERFIL['run_id']}</code> do perfil
({num(EXEC_PERFIL['duracao_min'], 1)} min).</p>
<h3>Decisões de engenharia</h3>
<table><tbody>
<tr><td><strong>Camadas como schemas</strong></td><td>A Free Edition não permite criar catálogo, então as camadas viraram
<code>workspace.tcc_bronze</code>, <code>tcc_silver</code>, <code>tcc_gold</code>, <code>tcc_ml</code> e <code>tcc_relatorios</code>.</td></tr>
<tr><td><strong>Tabelas gerenciadas</strong></td><td>No lugar de Delta por caminho no Volume: com governança, linhagem e
histórico no Unity Catalog (<code>DESCRIBE HISTORY</code>, <code>RESTORE</code>).</td></tr>
<tr><td><strong>Datas com <code>try_cast</code></strong></td><td>As colunas <code>*D</code> e <code>date_decision</code> chegavam como string.
Com ANSI ligado, <code>to_date</code> derrubaria o job; com <code>try_cast</code>, a validação conta as perdas (resultado: zero).</td></tr>
<tr><td><strong>Comentários de coluna</strong></td><td>A descrição do <code>feature_definitions.csv</code> vai como metadado da coluna no
próprio <code>select</code>: {COMENTADAS} colunas comentadas, sem um <code>ALTER</code> por coluna.</td></tr>
<tr><td><strong>Liquid clustering</strong></td><td><code>CLUSTER BY (case_id)</code> em <code>credit_bureau_a_1</code>,
<code>credit_bureau_a_2</code>, <code>applprev_1</code> e <code>applprev_2</code>, as tabelas que a Fase 2 agrega por caso.</td></tr>
<tr><td><strong>Paralelismo</strong></td><td><code>for_each</code> com concorrência 4; as fontes maiores entram primeiro na lista.
A ingestão das 17 fontes, com {num(TOTAL_LINHAS)} linhas, levou {num(tarefas.get('ingestao'), 1)} min.</td></tr>
<tr><td><strong>Idempotência</strong></td><td>Toda escrita é <code>overwrite</code>; reexecutar o Job reproduz as mesmas tabelas.
O parâmetro <code>fontes</code> permite reprocessar só algumas.</td></tr>
</tbody></table>
<h3>Decisões de data science</h3>
<table><tbody>
<tr><td><strong>Desenho A</strong></td><td>Desenvolvimento = safras de 2019; OOT = safras de 2020, reportado em dois blocos
(OOT_A: jan–mar/2020, pré-pandemia; OOT_B: abr–out/2020).</td></tr>
<tr><td><strong>DES/OOS 70/30</strong></td><td>Dentro de cada MONTH × target, ordenado por <code>xxhash64(case_id, "tcc-v2")</code>:
estratificado, sem <code>rand()</code>, reprodutível em qualquer cluster.</td></tr>
<tr><td><strong>Partição antes do target</strong></td><td>Gravada na spine antes de qualquer etapa supervisionada. Binning, seleção
e ajuste (Fase 3) só enxergam DES.</td></tr>
<tr><td><strong>Uso do target neste relatório</strong></td><td>Só a taxa de maus por presença de registro, calculada em DES. Nenhuma
estatística olha OOS ou OOT.</td></tr>
</tbody></table>
"""
    return h


def secao_populacao():
    rot = [str(m) for m in MESES]
    por = {(v["particao"], v["MONTH"]): v for v in D["volumetria"]}
    series = [(p, f"--serie-{i + 1}", [por.get((p, m), {}).get("casos", 0) for m in MESES])
              for i, p in enumerate(["DES", "OOS", "OOT"])]
    i_oot = MESES.index(202001)
    i_oot_b = MESES.index(202004)

    def dica(i, j):
        m = MESES[i]
        p = series[j][0]
        v = por.get((p, m))
        return f"{mes(m)} · {p}: {num(v['casos'])} casos, {num(v['maus'])} maus ({pct(v['taxa_maus'], 2)})"

    g1 = barras_empilhadas(rot, series, "Casos por safra e partição", rotulo_x=lambda s: mes(int(s)), dica=dica,
                           marcas_x={i_oot: "OOT_A", i_oot_b: "OOT_B"})
    taxa = []
    for m in MESES:
        c = sum(por.get((p, m), {}).get("casos", 0) for p in ("DES", "OOS", "OOT"))
        b = sum(por.get((p, m), {}).get("maus", 0) for p in ("DES", "OOS", "OOT"))
        taxa.append((c, b, b / c))
    g2 = linha(rot, [t[2] for t in taxa], "Taxa de maus por safra", rotulo_x=lambda s: mes(int(s)),
               marcas_x={i_oot: "OOT_A", i_oot_b: "OOT_B"},
               dica=lambda i: f"{mes(MESES[i])}: {pct(taxa[i][2], 2)} ({num(taxa[i][1])} de {num(taxa[i][0])})")

    sem = defaultdict(lambda: {"casos": 0, "maus": 0, "part": set()})
    for s in D["semanas"]:
        sem[s["WEEK_NUM"]]["casos"] += s["casos"]
        sem[s["WEEK_NUM"]]["maus"] += s["maus"]
        sem[s["WEEK_NUM"]]["part"].add(s["particao"])
    semanas = sorted(sem)
    g3 = linha([str(w) for w in semanas], [sem[w]["maus"] / sem[w]["casos"] for w in semanas],
               "Taxa de maus por semana", rotulo_x=lambda s: s if int(s) % 5 == 0 else "",
               dica=lambda i: f"semana {semanas[i]}: {pct(sem[semanas[i]]['maus'] / sem[semanas[i]]['casos'], 2)} "
                              f"({num(sem[semanas[i]]['casos'])} casos, {'/'.join(sorted(sem[semanas[i]]['part']))})")

    linhas_ = []
    for p, per in (("DES", "DEV"), ("OOS", "DEV"), ("OOT", "OOT_A"), ("OOT", "OOT_B")):
        vs = [v for v in D["volumetria"] if v["particao"] == p and v["periodo"] == per]
        c, b = sum(v["casos"] for v in vs), sum(v["maus"] for v in vs)
        ms = sorted(v["MONTH"] for v in vs)
        linhas_.append((p, per, f"{mes(ms[0])} a {mes(ms[-1])}", num(c), pct(c / POP, 1), num(b), pct(b / c, 2)))
    linhas_.append(("<strong>Total</strong>", "", "01/19 a 10/20", f"<strong>{num(POP)}</strong>", "100,0%",
                    f"<strong>{num(MAUS)}</strong>", pct(MAUS / POP, 2)))

    tabela_mes = tabela(
        ["Safra", "Casos", "DES", "OOS", "OOT", "Maus", "Taxa", "Fração DES (dentro de 2019)"],
        [(mes(m), num(taxa[i][0]), num(por.get(("DES", m), {}).get("casos")), num(por.get(("OOS", m), {}).get("casos")),
          num(por.get(("OOT", m), {}).get("casos")), num(taxa[i][1]), pct(taxa[i][2], 2),
          pct(por[("DES", m)]["casos"] / taxa[i][0], 2) if ("DES", m) in por else "—")
         for i, m in enumerate(MESES)],
        numericas=[1, 2, 3, 4, 5, 6, 7], classe="compacta")

    col_spine = tabela(["Coluna", "Tipo", "Comentário no Unity Catalog"],
                       [(f"<code>{c['column_name']}</code>", c["data_type"], e(c["comment"] or "")) for c in D["spine_colunas"]])

    return f"""
<p>A spine (<code>tcc_silver.spine</code>) tem {num(POP)} linhas, uma por <code>case_id</code>, e {num(MAUS)} maus
({pct(MAUS / POP, 2)}). As safras vão de jan/2019 a out/2020 (22 meses, semanas 0 a {semanas[-1]}).</p>
{tabela(["Partição", "Período", "Safras", "Casos", "% da população", "Maus", "Taxa de maus"], linhas_, numericas=[3, 4, 5, 6])}
<div class="figura"><h4>Casos por safra e partição</h4>
<p class="sub">A linha tracejada marca o início do OOT (jan/2020) e do bloco OOT_B (abr/2020). Passe o mouse para ver os valores.</p>
{legenda([("--serie-1", "DES"), ("--serie-2", "OOS"), ("--serie-3", "OOT")])}{g1}</div>
<div class="figura"><h4>Taxa de maus por safra</h4>
<p class="sub">Sobe de {pct(taxa[0][2], 2)} em jan/2019 para o pico de {pct(max(t[2] for t in taxa), 2)} no OOT_A e cai para
{pct(taxa[-1][2], 2)} em out/2020. O OOT_A é o período mais arriscado; o OOT_B, o mais benigno.</p>{g2}</div>
<div class="figura"><h4>Taxa de maus por semana (WEEK_NUM)</h4>
<p class="sub">É a granularidade da métrica de estabilidade da competição (Gini por semana). Semanas do fim da série têm
poucos casos e oscilam mais.</p>{g3}</div>
<details><summary>Volumetria por safra (tabela)</summary><div>
<p class="sub">A fração DES fica em 70,0% em todas as safras de 2019: a estratificação MONTH × target funcionou. Maior desvio
medido nos estratos: abaixo de 1 ponto percentual (checado no notebook <code>03_spine</code>).</p>{tabela_mes}</div></details>
<h3>Colunas da spine</h3>{col_spine}
"""


def secao_inventario():
    linhas_ = []
    for f in ORDEM_FONTES:
        p, i = POR_FONTE[f], INV[f]
        linhas_.append((
            f"<code>{f}</code>", SOBRE[f][0], num(p["linhas"]), num(p["colunas"]),
            f"{p['n_numericas']} / {p['n_categoricas']} / {p['n_datas']} / {p['n_booleanas']}",
            num(p["casos"]), pct(p["pct_populacao"], 1),
            num(p["registros_por_caso_media"], 1), f"{num(p['registros_por_caso_p50'])} / {num(p['registros_por_caso_p95'])} / {num(p['registros_por_caso_max'])}",
            num(p["max_num_group1"]) if p["max_num_group1"] is not None else "—",
            num(i["colunas_comentadas"]), i["clustering"] or "—",
            "ok" if not i["problemas"] else e(i["problemas"]),
        ))
    h = f"""<p>Uma linha por fonte. <em>Depth</em> é o nível do Kaggle: 0 = uma linha por caso; 1 = histórico (uma linha por
contrato, pedido ou registro); 2 = detalhe do histórico. As colunas de tipo contam numéricas / categóricas / datas / booleanas,
sem as chaves.</p>
{tabela(["Fonte", "Depth", "Linhas", "Colunas", "Num / Cat / Data / Bool", "Casos", "% população",
         "Registros por caso (média)", "p50 / p95 / máx", "máx num_group1", "Colunas comentadas", "Clustering", "Validação"],
        linhas_, numericas=[1, 2, 3, 5, 6, 7, 9, 10])}
<div class="figura"><h4>Cobertura da população por fonte</h4>
<p class="sub">Percentual dos {num(POP)} casos com pelo menos um registro na fonte.</p>
{barras_horizontais(ORDEM_FONTES, [POR_FONTE[f]['pct_populacao'] for f in ORDEM_FONTES], 'Cobertura por fonte', maximo=1,
                    dicas=[f"{f}: {pct(POR_FONTE[f]['pct_populacao'], 1)} ({num(POR_FONTE[f]['casos'])} casos)" for f in ORDEM_FONTES])}</div>
<h3>O que é cada fonte</h3>
{tabela(["Fonte", "Depth", "Conteúdo"], [(f"<code>{f}</code>", SOBRE[f][0], SOBRE[f][1]) for f in ORDEM_FONTES])}
"""
    return h


def secao_cobertura():
    i_oot = MESES.index(202001)
    hm = heatmap(ORDEM_FONTES, MESES, lambda i, j: COB[ORDEM_FONTES[i]][MESES[j]]["pct_cobertura"],
                 "Cobertura por fonte e safra", rotulo_col=lambda m: mes(m), marcas_col={i_oot: "OOT"})
    linhas_ = [(f"<code>{f}</code>", pct(mn, 1), pct(mx, 1), pct(d19, 1), pct(d20, 1),
                num((d20 - d19) * 100, 1) + " p.p.")
               for f, mn, mx, d19, d20 in VARIACAO]
    instaveis = [f for f, mn, mx, *_ in VARIACAO if mx - mn > 0.2]
    return f"""<p>Percentual dos casos de cada safra com pelo menos um registro na fonte. É a forma de ver o problema DS-06
da V1 (<em>o bin "Missing" codifica a safra, não o cliente</em>): se a cobertura muda com o tempo, a ausência de registro
vira um marcador de período.</p>
<div class="figura"><h4>Cobertura por fonte e safra</h4>
<p class="sub">Escala sequencial de 0% (claro) a 100% (escuro). A linha marca o início do OOT. Passe o mouse para os valores.</p>
{escala_sequencial()}{hm}</div>
<div class="caixa"><p><strong>{len(instaveis)} fontes têm variação de cobertura maior que 20 pontos percentuais entre safras:</strong>
{", ".join(f"<code>{f}</code>" for f in instaveis)}.</p>
<p>Os casos extremos são os registros fiscais (cada provedor cobre só uma janela de tempo), <code>other_1</code> (só existe a
partir de jan/2020), <code>person_2</code> (cai de 100% para 46% em 2020) e os bureaus A e B (baixa cobertura em jan/2019).</p></div>
{tabela(["Fonte", "Mínimo mensal", "Máximo mensal", "2019 (DEV)", "2020 (OOT)", "Diferença OOT − DEV"], linhas_, numericas=[1, 2, 3, 4, 5])}
"""


def secao_datas():
    ordem = sorted(DATAS, key=lambda r: -(r["pct_depois"] or 0))
    cont = Counter(r["classe"] for r in DATAS)
    rot = {"consulta": "Data de consulta", "planejada": "Data planejada", "mista": "Evento misto", "passado": "Evento passado"}
    linhas_ = [(f"<code>{r['fonte']}</code>", f"<code>{r['coluna']}</code>", f'<span class="etq">{rot[r["classe"]]}</span>',
                num(r["nao_nulos"]), pct(r["pct_antes"], 2), pct(r["pct_mesmo_dia"], 2), pct(r["pct_depois"], 2),
                num(r["dias_min"]), num(r["dias_p01"]), num(r["dias_p50"]), num(r["dias_p99"]), num(r["dias_max"]))
               for r in ordem]
    top = [r for r in ordem if (r["pct_depois"] or 0) > 0.001][:30]
    graf = barras_horizontais([f"{r['fonte']}.{r['coluna']}" for r in top], [r["pct_depois"] for r in top],
                              "Registros com data após a decisão", maximo=1)
    acima = sorted((r for r in DATAS if (r["dias_max"] or 0) > 14), key=lambda r: -r["dias_max"])
    return f"""<p>Para cada coluna de data das tabelas auxiliares, a distância em dias até a <code>date_decision</code> do caso
(negativo = antes da decisão). É a medida direta do risco de vazamento temporal (DS-02): um evento posterior à decisão não
existia quando o crédito foi concedido.</p>
{cartoes([(rot[k], str(cont.get(k, 0)), v) for k, v in (
        ("consulta", "metadado, 0 a +14 dias"), ("planejada", "fim previsto, futuro legítimo"),
        ("mista", "> 1% dos registros após a decisão"), ("passado", "≤ 1% após a decisão"))])}
<div class="caixa"><p><strong>O teto de +14 dias.</strong> Em {MAX14} das {len(DATAS)} colunas de data, o maior valor após a decisão
está entre +1 e +14 dias. É um padrão de construção da base (datas deslocadas em até duas semanas em relação à decisão), não
comportamento de cliente. As {len(acima)} exceções são datas planejadas ou de vencimento e poucas datas de início:
{", ".join(f"<code>{r['coluna']}</code> (+{num(r['dias_max'])})" for r in acima)}.</p>
<p><strong>Regra proposta para a Fase 2:</strong> usar só eventos com data <em>estritamente anterior</em> à
<code>date_decision</code> (corte conservador); tratar as {cont.get('consulta', 0)} datas de consulta como metadado (nunca como
âncora de janela) e as datas planejadas como "dias até o vencimento", não como evento.</p></div>
<div class="figura"><h4>Percentual de registros com data após a decisão</h4>
<p class="sub">As 30 colunas com maior percentual (das {len(DATAS)} colunas de data).</p>{graf}</div>
{tabela(["Fonte", "Coluna", "Natureza", "Não nulos", "Antes", "No dia", "Depois", "Mín (dias)", "p01", "Mediana", "p99", "Máx"],
        linhas_, numericas=[3, 4, 5, 6, 7, 8, 9, 10, 11], classe="compacta", busca=True, id_="tab-datas")}
"""


def secao_qualidade():
    series = [(FAIXAS[k], f"--nulo-{k}", [NULOS[f][k] for f in ORDEM_FONTES]) for k in range(5)]
    cores = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
    estilo = "<style>" + "".join(f":root {{ --nulo-{k}: {c}; }}" for k, c in enumerate(cores)) + "</style>"
    # barras empilhadas horizontais em percentual de colunas por fonte
    linhas_svg = []
    esq, alt, largura = 150, 22, 760
    util = largura - esq - 20
    for i, f in enumerate(ORDEM_FONTES):
        total = sum(NULOS[f])
        x = esq
        y = 6 + i * alt
        linhas_svg.append(f'<text class="eixo" x="{esq - 8}" y="{y + 14}" text-anchor="end">{f}</text>')
        for k in range(5):
            w = NULOS[f][k] / total * util if total else 0
            if w > 0:
                linhas_svg.append(f'<rect class="marca" x="{x + 1:.1f}" y="{y + 2}" width="{max(w - 2, 0.5):.1f}" height="{alt - 6}" rx="2" '
                                  f'style="fill: var(--nulo-{k})" data-dica="{f} · nulos {FAIXAS[k]}: {NULOS[f][k]} de {total} colunas"/>')
            x += w
    svg = f'<svg class="grafico" viewBox="0 0 {largura} {alt * len(ORDEM_FONTES) + 12}" role="img" aria-label="Faixas de nulos">{"".join(linhas_svg)}</svg>'

    def lista_colunas(cs, extra):
        return tabela(["Fonte", "Coluna", "Descrição", extra[0]],
                      [(f"<code>{c['fonte']}</code>", f"<code>{c['coluna']}</code>", e(c.get("descricao") or ""), extra[1](c)) for c in cs],
                      classe="compacta")

    desconhecido = sorted({(c["fonte"], c["coluna"]): c for c in COM_DESCONHECIDO}.values(), key=lambda c: -c["pct"])
    return f"""{estilo}
<h3>Valores ausentes</h3>
<p>Distribuição das variáveis (sem as chaves) por faixa de percentual de nulos. Nas tabelas de histórico, o nulo é por
<em>registro</em>; a ausência de registro do caso aparece na cobertura (seção anterior).</p>
<div class="figura"><h4>Variáveis por faixa de nulos, em cada fonte</h4>
{legenda([(f"--nulo-{k}", FAIXAS[k]) for k in range(5)])}{svg}</div>
{tabela(["Fonte"] + FAIXAS + ["Total"], [(f"<code>{f}</code>", *[str(v) for v in NULOS[f]], str(sum(NULOS[f]))) for f in ORDEM_FONTES],
        numericas=[1, 2, 3, 4, 5, 6], classe="compacta")}
<h3>Código de "desconhecido" (<code>{CODIGO_DESCONHECIDO}</code>)</h3>
<p>O Kaggle mascarou as categorias com hashes de 8 caracteres. O valor <code>{CODIGO_DESCONHECIDO}</code> é a moda de
{len(desconhecido)} colunas categóricas, com participação de até {pct(max(c['pct'] for c in desconhecido), 1)}, e se comporta
como "sem informação". Na Fase 2 ele deve ser tratado como nulo (com uma contagem de presença separada).</p>
<details><summary>Colunas em que <code>{CODIGO_DESCONHECIDO}</code> aparece entre os 10 valores mais frequentes ({len(desconhecido)})</summary><div>
{tabela(["Fonte", "Coluna", "Posição", "% dos não nulos"], [(f"<code>{c['fonte']}</code>", f"<code>{c['coluna']}</code>", str(c['rank']), pct(c['pct'], 1)) for c in desconhecido], numericas=[2, 3], classe="compacta")}</div></details>
<h3>Variáveis constantes ({len(CONSTANTES)})</h3>
<p>Um único valor distinto (fora os nulos). Não carregam informação e saem antes da modelagem.</p>
{lista_colunas(CONSTANTES, ("% nulos", lambda c: pct(c['pct_nulos'], 1)))}
<h3>Datas sentinela ({len(SENTINELAS_DATA)})</h3>
<p>Datas antes de 1901 ou depois de 2050 (ex.: <code>1900-01-15</code>, <code>2098-01-15</code>): marcadores de "sem data" ou
"sem vencimento", não eventos reais.</p>
{lista_colunas(SENTINELAS_DATA, ("Intervalo", lambda c: f"{fmt_data(c['data_min'])} a {fmt_data(c['data_max'])}"))}
<h3>Valores numéricos extremos ({len(EXTREMOS)})</h3>
<p>Variáveis cujo máximo passa de 100 vezes o percentil 99. Exemplos: atraso (DPD) de 657 mil dias, garantia de 98,8 bilhões.
São candidatas a sentinela ou erro de digitação (DS-31). Na Fase 2, as agregações usam medianas e percentis além de médias,
e os valores impossíveis viram nulo com flag.</p>
<details><summary>Ver as {len(EXTREMOS)} variáveis</summary><div>
{lista_colunas(EXTREMOS, ("p99 → máximo", lambda c: f"{compacto(c['p99'])} → {compacto(c['maximo'])}"))}</div></details>
<h3>Categóricas de alta cardinalidade ({len(ALTA_CARD)})</h3>
<p>Mais de 1.000 valores distintos (profissão, empregador, CEP, distrito). Não entram no binning direto; na Fase 2 viram
contagens, frequência relativa ou ficam fora.</p>
{lista_colunas(ALTA_CARD, ("Distintos (aprox.)", lambda c: num(c['distintos_aprox'])))}
"""


def secao_sinal():
    linhas_ = []
    for f in ORDEM_FONTES:
        p = POR_FONTE[f]
        com, sem = p["taxa_maus_des_com_registro"], p["taxa_maus_des_sem_registro"]
        if f == "train_base":
            continue
        razao = (com / sem) if (com is not None and sem) else None
        barra = lambda v: f'<span class="barra-pct" style="width:{(v or 0) / 0.07 * 120:.0f}px"></span> {pct(v, 2)}' if v is not None else "sem casos"
        linhas_.append((f"<code>{f}</code>", pct(p["pct_populacao"], 1), barra(com), barra(sem),
                        num(razao, 2) + "×" if razao else "—"))
    return f"""<p>Taxa de maus em <strong>DES</strong> entre os casos que têm pelo menos um registro na fonte e os que não têm.
É descritivo (não é seleção de variável) e usa só a partição de desenvolvimento.</p>
{tabela(["Fonte", "Cobertura", "Taxa de maus com registro", "Taxa de maus sem registro", "Razão"], linhas_, numericas=[1, 4])}
<ul>
<li><strong>Bureau B</strong> (<code>credit_bureau_b_*</code>): quem aparece tem o dobro da taxa de maus. A cobertura é de 2,4%,
mas o sinal é forte.</li>
<li><strong>Pedidos anteriores</strong> (<code>applprev_*</code>): ter histórico de pedidos aumenta o risco
({pct(POR_FONTE['applprev_1']['taxa_maus_des_com_registro'], 2)} contra {pct(POR_FONTE['applprev_1']['taxa_maus_des_sem_registro'], 2)}).</li>
<li><strong>Depósito e cartão de débito</strong>: relacionamento bancário reduz o risco (cerca de 2,3% contra 3,1%).</li>
<li><code>tax_registry_b_1</code> e <code>other_1</code> não têm casos em DES: não podem ser usados por um modelo ajustado em 2019.</li>
</ul>"""


def resumo_coluna(c):
    p = c["papel"]
    if p == "numerica":
        return (f"mín {compacto(c['minimo'])} · p25 {compacto(c['p25'])} · <strong>med {compacto(c['p50'])}</strong> · "
                f"p75 {compacto(c['p75'])} · p99 {compacto(c['p99'])} · máx {compacto(c['maximo'])}<br>"
                f"<span class='sub'>média {compacto(c['media'])} · dp {compacto(c['desvio'])} · zeros {pct(c['pct_zeros'], 1)}"
                f"{' · negativos ' + pct(c['pct_negativos'], 1) if c['pct_negativos'] else ''}</span>")
    if p == "data":
        return f"{fmt_data(c['data_min'])} · <strong>med {fmt_data(c['data_p50'])}</strong> · {fmt_data(c['data_max'])}"
    if p in ("categorica", "booleana"):
        top = CATS.get((c["fonte"], c["coluna"]), [])[:5]
        return " · ".join(f"<code>{e(t['valor'])}</code> {pct(t['pct'], 1)}" for t in top) or "—"
    return ""


def secao_dicionario():
    blocos = []
    for f in ORDEM_FONTES:
        p = POR_FONTE[f]
        linhas_ = []
        for c in COLS[f]:
            barra = f'<span class="barra-pct" style="width:{c["pct_nulos"] * 60:.0f}px"></span> {pct(c["pct_nulos"], 1)}'
            linhas_.append((
                str(c["ordem"]), f"<code>{c['coluna']}</code>", e(c["descricao"] or ""),
                f'{c["papel"]}<br><span class="sub">{c["tipo"]}</span>', barra, num(c["distintos_aprox"]), resumo_coluna(c),
            ))
        tid = f"dic-{f}"
        blocos.append(f"""<details><summary><code>{f}</code> · {num(p['linhas'])} linhas · {p['colunas']} colunas ·
{pct(p['pct_populacao'], 1)} da população</summary><div>
<p class="sub">{SOBRE[f][1]} Depth {SOBRE[f][0]}. Para numéricas: mínimo, quartis, p99, máximo, média, desvio-padrão e % de
zeros. Para datas: mínimo, mediana e máximo. Para categóricas e booleanas: os 5 valores mais frequentes e sua participação nos não nulos.</p>
{tabela(["#", "Coluna", "Descrição (Kaggle)", "Papel / tipo", "% nulos", "Distintos", "Distribuição"], linhas_,
        numericas=[0, 5], classe="compacta", busca=True, id_=tid)}</div></details>""")
    return f"""<p>Todas as {num(len(D['colunas']))} colunas das 17 tabelas bronze, com a descrição oficial do Kaggle (a mesma gravada
como comentário no Unity Catalog) e as estatísticas descritivas. Os percentis vêm de <code>percentile_approx</code> com
acurácia 10.000 (a V1 usava 8, o que tornava os percentis inválidos, DS-19). "Distintos" é aproximado (HyperLogLog, erro ≈ 5%).</p>
{''.join(blocos)}"""


def secao_fase2():
    return f"""<p>O que este perfil muda no desenho da Fase 2 (features point-in-time):</p>
<table><tbody>
<tr><td><strong>Corte temporal</strong></td><td>Só eventos com data <em>estritamente anterior</em> à <code>date_decision</code>,
aplicado antes do <code>groupBy</code> (histórico completo, janelas e "registro atual"). Em <code>applprev_1</code>, isso exclui
{pct(next(r['pct_depois'] for r in DATAS if r['coluna'] == 'creationdate_885D'), 2)} dos pedidos.</td></tr>
<tr><td><strong>Âncoras de janela</strong></td><td>As {len(CONSULTA)} datas de consulta (<code>recorddate_4527225D</code>,
<code>responsedate_*</code>, <code>assignmentdate_4527235D</code>) saem das âncoras. <code>tax_registry_a</code> fica sem janelas
(ou usa a data do pagamento, se houver).</td></tr>
<tr><td><strong>Bureau A: ativos × encerrados</strong></td><td>Cada linha de <code>credit_bureau_a_1</code> pode trazer um contrato
<em>ativo</em> (colunas <code>dateofcredstart_739D</code>, <code>dateofcredend_289D</code>, <code>lastupdate_1112D</code>: 2,66 mi
não nulos) e um <em>encerrado</em> (<code>dateofcredstart_181D</code>, <code>dateofcredend_353D</code>, <code>lastupdate_388D</code>:
6,75 mi). 1,83 mi linhas têm os dois e 8,36 mi (52,4%) não têm nenhuma data de início. As descrições do dicionário para
<code>181D</code> e <code>739D</code> não batem com esse padrão. Proposta: duas visões (ativos e encerrados), cada uma com a sua
âncora, e a âncora atual da V2 (<code>181D</code>) deixa de valer para os ativos.</td></tr>
<tr><td><strong>Registros fiscais</strong></td><td>Unir <code>tax_registry_a/b/c</code> numa única família de features
("registro fiscal", com a fonte como atributo), para que a cobertura não codifique a safra. Avaliar a estabilidade da cobertura.</td></tr>
<tr><td><strong>Sentinelas</strong></td><td><code>{CODIGO_DESCONHECIDO}</code> → nulo; datas em 1900 e após 2050 → nulo; DPD e valores
acima de limites plausíveis → nulo com flag (DS-31).</td></tr>
<tr><td><strong>Requerente</strong></td><td>Em <code>person_1</code>, as features do requerente vêm de <code>num_group1 = 0</code>; as
demais pessoas viram contagens (DS-34).</td></tr>
<tr><td><strong>Fontes só no OOT</strong></td><td><code>{"</code>, <code>".join(SO_OOT)}</code> não têm casos em DES: entram na
base com flag de presença, mas não podem ser selecionadas por um modelo ajustado em 2019.</td></tr>
<tr><td><strong>Estabilidade</strong></td><td>Gravar a cobertura por safra de cada feature (não só de cada fonte) para o funil de
seleção da Fase 3.</td></tr>
</tbody></table>"""


def secao_reproduzir():
    return """<pre><code># na pasta Databricks/
databricks bundle deploy -t dev -p DEFAULT
databricks bundle run tcc_v2_fase1 -t dev -p DEFAULT                       # Fase 1 completa (≈ 13 min)
databricks bundle run tcc_v2_fase1 -t dev -p DEFAULT --only perfil_bronze  # só o perfil (≈ 4 min)

# documentação (Python 3.12+, só stdlib)
py -3.12 Projeto_V2/documentacao/_gerador/exportar_fase1.py   # baixa as tabelas de tcc_relatorios
py -3.12 Projeto_V2/documentacao/_gerador/gerar_fase1.py      # gera relatório, grafo e excalidraw</code></pre>
<p>Tabelas de onde saem os números deste relatório: <code>workspace.tcc_relatorios.inventario_bronze</code>,
<code>volumetria_particao</code>, <code>perfil_fontes</code>, <code>perfil_colunas</code>, <code>perfil_categorias</code>,
<code>perfil_datas_decisao</code> e <code>cobertura_fonte_safra</code>, além de <code>tcc_silver.spine</code>.</p>"""


def gerar_relatorio():
    secoes = [
        ("resumo", "1. Resumo", secao_resumo()),
        ("feito", "2. O que foi feito", secao_feito()),
        ("populacao", "3. População e partição", secao_populacao()),
        ("inventario", "4. Inventário das fontes", secao_inventario()),
        ("cobertura", "5. Cobertura por safra", secao_cobertura()),
        ("datas", "6. Datas e a data da decisão", secao_datas()),
        ("qualidade", "7. Qualidade dos dados", secao_qualidade()),
        ("sinal", "8. Presença de registro e inadimplência (DES)", secao_sinal()),
        ("dicionario", "9. Dicionário descritivo de todas as variáveis", secao_dicionario()),
        ("fase2", "10. Implicações para a Fase 2", secao_fase2()),
        ("reproduzir", "11. Como reproduzir", secao_reproduzir()),
    ]
    sub = (f"TCC V2 — risco de crédito (Home Credit). Bronze, spine e perfil descritivo no Databricks. "
           f"Dados extraídos em {D['gerado_em'][:10]}; Job executado em {EXEC['inicio'][:10]}.")
    (PASTA / "fase1_relatorio.html").write_text(pagina("Relatório da Fase 1: bronze e população", sub, secoes), encoding="utf-8")


# ===========================================================================
# Grafo
# ===========================================================================

def gerar_grafo():
    t = {t["task"]: t["duracao_min"] for t in EXEC["tasks"]}
    t["perfil_bronze"] = EXEC_PERFIL["duracao_min"]

    def det_tabela(cab, linhas_, num_cols=()):
        th = "".join(f'<th class="{"n" if i in num_cols else ""}">{c}</th>' for i, c in enumerate(cab))
        tr = "".join("<tr>" + "".join(f'<td class="{"n" if i in num_cols else ""}">{v}</td>' for i, v in enumerate(l)) + "</tr>" for l in linhas_)
        return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"

    volume = No("volume", "Volume v2_projeto/train", ["32 arquivos parquet (Kaggle)", "17 fontes · strings para datas"], "fonte",
                "<p><code>/Volumes/workspace/00_dados/v2_projeto/parquet_files/train</code></p><p>Parquet da competição Home Credit "
                "– Credit Risk Model Stability. Fontes grandes vêm particionadas em vários arquivos (<code>credit_bureau_a_2</code> em 11). "
                "Os esquemas dos arquivos de uma mesma fonte são idênticos (verificado).</p>")
    config = No("config", "tcc_config.py", ["fontes, schemas, regras de tipo", "períodos e semente da partição"], "config",
                "<p>Módulo Python puro, fonte única da configuração. Importado por todos os notebooks e testado localmente "
                "(<code>tests/test_tcc_config.py</code>, 7 testes).</p><ul><li><code>FONTES</code>: 17 fontes, arquivos e clustering</li>"
                "<li><code>tipo_alvo</code>: colunas <code>*D</code> e <code>date_decision</code> → DATE</li>"
                "<li><code>MES_INICIO_OOT = 202001</code>, <code>MES_INICIO_OOT_B = 202004</code>, <code>PROPORCAO_DES = 0.70</code>, "
                "<code>SEMENTE_PARTICAO = \"tcc-v2\"</code></li></ul>")
    dic = No("dicionario", "feature_definitions.csv", ["465 descrições (Kaggle)"], "config",
             f"<p>Dicionário oficial. Cada descrição vira comentário da coluna na bronze ({COMENTADAS} colunas comentadas; "
             "algumas variáveis aparecem em mais de uma fonte). Atenção: há descrições inconsistentes com o dado, como as "
             "datas de início de contrato do bureau A.</p>")
    bundle = No("bundle", "Bundle (databricks.yml)", ["resources/tcc_v2_fase1.job.yml", "target dev · serverless"], "config",
                "<p>Define o Job com 5 tasks, os parâmetros <code>catalogo</code>, <code>prefixo_schema</code> e <code>fontes</code>, "
                "e o que é sincronizado para o workspace.</p><p><code>databricks bundle deploy -t dev</code> → "
                "<code>databricks bundle run tcc_v2_fase1</code></p>")

    preparar = No("preparar", "00_preparar", [f"cria 5 schemas · {num(t.get('preparar'), 1)} min"], "task",
                  "<p>Cria <code>workspace.tcc_bronze</code>, <code>tcc_silver</code>, <code>tcc_gold</code>, <code>tcc_ml</code> e "
                  "<code>tcc_relatorios</code>. Resolve o parâmetro <code>fontes</code> e publica a lista como <em>task value</em>, "
                  "que alimenta o <code>for_each</code>.</p>")
    ingestao = No("ingestao", "01_ingestao_fonte (for_each)", ["17 iterações · 4 em paralelo", f"{num(t.get('ingestao'), 1)} min"], "task",
                  "<p>Uma iteração por fonte:</p><ol><li>lê o parquet do Volume;</li><li>converte as colunas de data com "
                  "<code>try_cast(... AS DATE)</code>;</li><li>anexa a descrição como metadado <code>comment</code>;</li>"
                  "<li>grava a tabela gerenciada (<code>overwrite</code>), com <code>CLUSTER BY (case_id)</code> nas 4 maiores.</li></ol>")
    validar = No("validar", "02_validar_bronze", ["linhas e datas vs. origem", f"{num(t.get('validar_bronze'), 1)} min"], "task",
                 "<p>Para cada fonte: linhas da bronze = linhas do parquet; não nulos de cada coluna de data iguais antes e depois "
                 "da conversão; tipo <code>date</code>. Confere a <code>train_base</code> (1.526.659 casos únicos, 47.994 maus). "
                 "Grava o inventário <strong>antes</strong> de falhar, para o problema ficar registrado.</p>")
    spine_t = No("spine_task", "03_spine", ["partição por hash", f"{num(t.get('spine'), 1)} min"], "task",
                 "<p>Uma linha por caso. <code>percent_rank</code> sobre <code>xxhash64(case_id, \"tcc-v2\")</code> dentro de "
                 "MONTH × target: posição &lt; 0,70 → DES, senão OOS; safras ≥ 202001 → OOT. Asserts de grão, total de maus, "
                 "datas e estratificação (desvio &lt; 1 p.p.).</p>")
    perfil = No("perfil", "04_perfil_bronze", ["503 colunas · 17 fontes", f"{num(t.get('perfil_bronze'), 1)} min"], "task",
                "<p>Uma agregação por tabela para as estatísticas de coluna; um <code>explode</code> + <code>groupBy</code> para as "
                "categorias mais frequentes; join com a spine para cobertura por safra, registros por caso, distância das datas "
                "até a decisão e taxa de maus em DES por presença de registro.</p>")

    bronze_nos = []
    for f in ORDEM_FONTES:
        p, i = POR_FONTE[f], INV[f]
        linhas_ = [f"{compacto(p['linhas'])} linhas · {p['colunas']} col.", f"{pct(p['pct_populacao'], 0)} da população"
                   + (" · cluster" if i["clustering"] else "")]
        detalhe = (f"<p>{SOBRE[f][1]} Depth {SOBRE[f][0]}.</p>" + det_tabela(["Métrica", "Valor"], [
            ("Linhas (origem = bronze)", num(p["linhas"])), ("Colunas", str(p["colunas"])),
            ("Num / Cat / Data / Bool", f"{p['n_numericas']} / {p['n_categoricas']} / {p['n_datas']} / {p['n_booleanas']}"),
            ("Casos", num(p["casos"])), ("% da população", pct(p["pct_populacao"], 1)),
            ("Registros por caso: média / p95 / máx", f"{num(p['registros_por_caso_media'], 1)} / {num(p['registros_por_caso_p95'])} / {num(p['registros_por_caso_max'])}"),
            ("Datas perdidas no cast", num(i["datas_invalidas"])), ("Colunas comentadas", str(i["colunas_comentadas"])),
            ("Clustering", i["clustering"] or "—"),
            ("Taxa de maus em DES com / sem registro", f"{pct(p['taxa_maus_des_com_registro'], 2)} / {pct(p['taxa_maus_des_sem_registro'], 2)}"),
        ], (1,)))
        bronze_nos.append(No(f"b_{f}", f, linhas_, "bronze", detalhe))
    bronze = Grupo("bronze", "workspace.tcc_bronze · 17 tabelas", bronze_nos, "bronze",
                   f"<p>Tabelas gerenciadas, uma por fonte, com {num(TOTAL_LINHAS)} linhas no total. Esquema do Kaggle preservado; "
                   f"só as datas mudam de tipo.</p>")

    spine_tab = No("spine", "tcc_silver.spine", [f"{num(POP)} casos · 7 colunas", "case_id único · partição"], "silver",
                   det_tabela(["Partição", "Casos", "Maus", "Taxa"],
                              [(k, num(VOL[k]["casos"]), num(VOL[k]["maus"]), pct(VOL[k]["maus"] / VOL[k]["casos"], 2)) for k in ("DES", "OOS", "OOT")],
                              (1, 2, 3)))
    inventario = No("inventario", "inventario_bronze", ["17 linhas · 0 problemas"], "relatorio",
                    "<p>Conferência de cada fonte contra o parquet: linhas, colunas de data, datas perdidas, colunas comentadas e "
                    "clustering. Atualizada por <code>MERGE</code>.</p>")
    volumetria = No("volumetria", "volumetria_particao", ["partição × período × safra"], "relatorio",
                    "<p>Casos, maus e taxa por partição e safra: a tabela de desenho amostral do TCC.</p>")
    perfis = [
        No("perfil_fontes", "perfil_fontes", ["17 linhas"], "relatorio", "<p>Linhas, casos, registros por caso, cobertura e taxa de maus em DES por presença.</p>"),
        No("perfil_colunas", "perfil_colunas", [f"{len(D['colunas'])} linhas"], "relatorio", "<p>Nulos, distintos, quantis, média, desvio, zeros e negativos; intervalo das datas.</p>"),
        No("perfil_categorias", "perfil_categorias", [f"{len(D['categorias'])} linhas"], "relatorio", "<p>Top 10 valores de cada categórica e booleana.</p>"),
        No("perfil_datas", "perfil_datas_decisao", [f"{len(D['datas_decisao'])} colunas de data"], "relatorio", "<p>Distância de cada data até a decisão: antes, no dia, depois e quantis.</p>"),
        No("cobertura", "cobertura_fonte_safra", [f"{len(D['cobertura'])} linhas (17 × 22)"], "relatorio", "<p>% dos casos de cada safra com registro na fonte.</p>"),
    ]

    res_bronze = No("r_bronze", "Bronze íntegra", ["linhas = origem nas 17", "0 datas perdidas no cast"], "resultado",
                    "<p>Todas as validações passaram na execução de referência.</p>")
    res_part = No("r_part", "Partição (desenho A)", [f"DES {num(VOL['DES']['casos'])} · OOS {num(VOL['OOS']['casos'])}",
                                                     f"OOT {num(VOL['OOT']['casos'])} (A + B)"], "resultado",
                  "<p>Taxa de maus: DEV 3,09%, OOT_A 4,41%, OOT_B 2,19%. Fração DES de 70,0% em todas as safras de 2019.</p>")
    a_tax = No("a_tax", "Registros fiscais por período", ["c: 01–10/19 · a: 08/19–04/20", "b: 03/20 em diante"], "alerta",
               "<p>Cada provedor cobre uma janela de tempo; a ausência de registro codifica a safra. Proposta: unificar numa família só.</p>")
    a_datas = No("a_datas", f"{len(CONSULTA)} datas de consulta", ["sempre 0 a +14 dias", "não servem de âncora"], "alerta",
                 "<p><code>recorddate_4527225D</code>, <code>responsedate_*</code>, <code>assignmentdate_4527235D</code>. "
                 "O teto de +14 dias se repete em quase todas as datas: deslocamento sistemático da base.</p>")
    a_sent = No("a_sent", "Sentinelas e desconhecidos", [f"'{CODIGO_DESCONHECIDO}' em {len({(c['fonte'], c['coluna']) for c in COM_DESCONHECIDO})} colunas",
                                                        "datas 1900/2098 · DPD 657 mil"], "alerta",
                "<p>Viram nulo (com flag) na Fase 2.</p>")
    a_cob = No("a_cob", "Cobertura muda com a safra", ["bureau A: 55% → 97%", "person_2: 100% → 46%"], "alerta",
               "<p>Variáveis dessas fontes precisam de análise de estabilidade (PSI) antes de entrar no modelo.</p>")
    a_bur = No("a_bur", "Bureau A: ativos × encerrados", ["mesma linha, datas distintas", "52% sem data de início"], "alerta",
               "<p>Ativos: <code>dateofcredstart_739D</code>, <code>dateofcredend_289D</code>, <code>lastupdate_1112D</code> (2,66 mi). "
               "Encerrados: <code>dateofcredstart_181D</code>, <code>dateofcredend_353D</code>, <code>lastupdate_388D</code> (6,75 mi). "
               "1,83 mi linhas têm os dois. Fase 2: duas visões, cada uma com a sua âncora.</p>")

    colunas = [
        ("Origem e código", [volume, config, dic, bundle]),
        ("Job tcc_v2_fase1 (serverless)", [preparar, ingestao, validar, spine_t, perfil]),
        ("Bronze", [bronze]),
        ("Silver e relatórios", [spine_tab, inventario, volumetria] + perfis),
        ("Resultados e achados", [res_bronze, res_part, a_tax, a_datas, a_bur, a_sent, a_cob]),
    ]
    arestas = [
        Aresta("preparar", "ingestao", "dep", "fontes"), Aresta("ingestao", "validar", "dep"),
        Aresta("validar", "spine_task", "dep"), Aresta("spine_task", "perfil", "dep"),
        Aresta("config", "preparar"), Aresta("bundle", "preparar"),
        Aresta("volume", "ingestao", rotulo="parquet"), Aresta("dicionario", "ingestao", rotulo="comentários"),
        Aresta("ingestao", "bronze", rotulo="grava"), Aresta("bronze", "validar"), Aresta("b_train_base", "spine_task"),
        Aresta("validar", "inventario"), Aresta("spine_task", "spine"), Aresta("spine_task", "volumetria"),
        Aresta("bronze", "perfil"), Aresta("spine", "perfil"),
        *[Aresta("perfil", p.id) for p in perfis],
        Aresta("inventario", "r_bronze"), Aresta("spine", "r_part"), Aresta("cobertura", "a_tax"),
        Aresta("perfil_datas", "a_datas"), Aresta("perfil_datas", "a_bur"),
        Aresta("perfil_categorias", "a_sent"), Aresta("perfil_colunas", "a_sent"),
        Aresta("cobertura", "a_cob"),
    ]
    g = Grafo("Fase 1 — bronze, spine e perfil descritivo",
              f"Do parquet do Kaggle às tabelas gerenciadas no Unity Catalog, à população com partição DES/OOS/OOT e ao perfil de "
              f"todas as variáveis. Job serverless definido em bundle: {num(EXEC['duracao_min'], 1)} min + "
              f"{num(EXEC_PERFIL['duracao_min'], 1)} min de perfil.",
              colunas, arestas,
              rodape=f"Números da execução {EXEC['run_id']} ({EXEC['inicio'][:10]}) e do perfil {EXEC_PERFIL['run_id']}. "
                     f"Relatório completo: fase1_relatorio.html.")
    g.html(PASTA / "fase1_grafo.html")
    g.excalidraw(PASTA / "fase1_grafo.excalidraw")


if __name__ == "__main__":
    gerar_relatorio()
    gerar_grafo()
    for nome in ("fase1_relatorio.html", "fase1_grafo.html", "fase1_grafo.excalidraw"):
        print(f"{nome}: {(PASTA / nome).stat().st_size / 1024:.0f} KB")
