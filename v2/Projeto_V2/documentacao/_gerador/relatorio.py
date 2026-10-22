"""
Peças do relatório HTML: página, tabelas, cartões de número e gráficos em SVG.

Gráficos seguem a paleta de referência do skill de visualização (categórica em ordem fixa,
sequencial azul de um tom só, tema claro e escuro definidos por tokens) e têm tooltip por marca.
Sem bibliotecas externas: o HTML final é um arquivo único que abre offline.
"""

import html
import math
from typing import Callable, Dict, List, Optional, Sequence

e = html.escape

# Categórica (ordem fixa, nunca reciclada) — claro / escuro
SERIES_CLARO = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_ESCURO = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
# Sequencial azul (100 -> 700)
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
       "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


# ---------------------------------------------------------------------------
# Formatação (padrão brasileiro)
# ---------------------------------------------------------------------------

def num(v, casas=0) -> str:
    if v is None:
        return "—"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return "—"
    s = f"{v:,.{casas}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(v, casas=1) -> str:
    return "—" if v is None else num(v * 100, casas) + "%"


def compacto(v) -> str:
    """Número curto para estatísticas: até 4 algarismos significativos."""
    if v is None:
        return "—"
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e9:
        return num(v / 1e9, 2) + " bi"
    if a >= 1e6:
        return num(v / 1e6, 2) + " mi"
    if a >= 1e4:
        return num(v, 0)
    if a >= 100:
        return num(v, 1)
    if a >= 1:
        return num(v, 2)
    return num(v, 4)


def mes(m: int) -> str:
    return f"{str(m)[4:]}/{str(m)[2:4]}"


# ---------------------------------------------------------------------------
# Blocos de página
# ---------------------------------------------------------------------------

def tabela(cabecalho: Sequence[str], linhas: List[Sequence], numericas: Sequence[int] = (),
           classe: str = "", busca: bool = False, id_: str = "") -> str:
    th = "".join(f'<th class="{"n" if i in numericas else ""}">{c}</th>' for i, c in enumerate(cabecalho))
    corpo = []
    for l in linhas:
        corpo.append("<tr>" + "".join(
            f'<td class="{"n" if i in numericas else ""}">{c}</td>' for i, c in enumerate(l)) + "</tr>")
    campo = (f'<input class="busca" type="search" placeholder="Filtrar linhas…" data-alvo="{id_}" '
             f'aria-label="Filtrar tabela">') if busca else ""
    return (f'{campo}<div class="tabela-rolagem"><table class="{classe}" id="{id_}"><thead><tr>{th}</tr></thead>'
            f'<tbody>{"".join(corpo)}</tbody></table></div>')


def cartoes(itens: List[tuple]) -> str:
    """[(rótulo, valor, nota)] -> fileira de cartões de número."""
    return '<div class="cartoes">' + "".join(
        f'<div class="cartao"><div class="rotulo">{r}</div><div class="valor">{v}</div>'
        f'<div class="nota">{n}</div></div>' for r, v, n in itens) + "</div>"


def legenda(itens: List[tuple]) -> str:
    """[(cor_var, rótulo)]"""
    return '<div class="legenda">' + "".join(
        f'<span><i style="background: var({c})"></i>{r}</span>' for c, r in itens) + "</div>"


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------

def _eixo_y(y0, y1, h, x0, largura, fmt, passos=4):
    s = []
    for i in range(passos + 1):
        v = y0 + (y1 - y0) * i / passos
        y = h - (v - y0) / (y1 - y0) * h if y1 > y0 else h
        s.append(f'<line class="grade" x1="{x0}" x2="{largura}" y1="{y:.1f}" y2="{y:.1f}"/>')
        s.append(f'<text class="eixo" x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end">{fmt(v)}</text>')
    return "".join(s)


def _teto(v):
    if v <= 0:
        return 1
    p = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * p >= v:
            return m * p
    return 10 * p


def barras_empilhadas(categorias: List[str], series: List[tuple], titulo: str,
                      fmt_y: Callable = compacto, altura: int = 260, rotulo_x: Callable = str,
                      dica: Optional[Callable] = None, marcas_x: Dict[int, str] = None) -> str:
    """series = [(nome, var_cor, [valores por categoria])]"""
    n = len(categorias)
    largura, esq, base = max(640, n * 34 + 70), 64, altura
    totais = [sum(s[2][i] or 0 for s in series) for i in range(n)]
    topo = _teto(max(totais))
    passo = (largura - esq - 10) / n
    lb = max(6, passo - 6)
    svg = [f'<svg class="grafico" viewBox="0 0 {largura} {altura + 46}" role="img" aria-label="{e(titulo)}">',
           f'<g transform="translate(0,10)">{_eixo_y(0, topo, base, esq, largura, fmt_y)}']
    for i in range(n):
        x = esq + i * passo + 3
        acum = 0
        for j, (nome, cor, valores) in enumerate(series):
            v = valores[i] or 0
            if v <= 0:
                continue
            h = v / topo * base
            y = base - (acum + v) / topo * base
            texto = dica(i, j) if dica else f"{categorias[i]} · {nome}: {num(v)}"
            # 2px de respiro entre segmentos empilhados
            svg.append(f'<rect class="marca" x="{x:.1f}" y="{y + 1:.1f}" width="{lb:.1f}" height="{max(h - 2, 0.5):.1f}" '
                       f'rx="2" style="fill: var({cor})" data-dica="{e(texto)}"/>')
            acum += v
        if n <= 30 or i % 2 == 0:
            svg.append(f'<text class="eixo" x="{x + lb / 2:.1f}" y="{base + 16}" text-anchor="middle">{e(rotulo_x(categorias[i]))}</text>')
    for i, rot in (marcas_x or {}).items():
        x = esq + i * passo
        svg.append(f'<line class="marco" x1="{x:.1f}" x2="{x:.1f}" y1="-6" y2="{base}"/>'
                   f'<text class="eixo forte" x="{x + 4:.1f}" y="2">{e(rot)}</text>')
    svg.append(f'<line class="base" x1="{esq}" x2="{largura}" y1="{base}" y2="{base}"/></g></svg>')
    return "".join(svg)


def linha(categorias: List[str], valores: List[float], titulo: str, fmt_y: Callable = pct,
          altura: int = 220, rotulo_x: Callable = str, marcas_x: Dict[int, str] = None,
          dica: Optional[Callable] = None, cor: str = "--serie-1") -> str:
    n = len(categorias)
    largura, esq = max(640, n * 34 + 70), 64
    topo = _teto(max(v for v in valores if v is not None) * 1.1)
    passo = (largura - esq - 10) / n
    pts = [(esq + i * passo + passo / 2, altura - (v or 0) / topo * altura) for i, v in enumerate(valores)]
    caminho = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
    svg = [f'<svg class="grafico" viewBox="0 0 {largura} {altura + 46}" role="img" aria-label="{e(titulo)}">',
           f'<g transform="translate(0,10)">{_eixo_y(0, topo, altura, esq, largura, fmt_y)}',
           f'<path class="serie-linha" d="{caminho}" style="stroke: var({cor})"/>']
    for i, (x, y) in enumerate(pts):
        texto = dica(i) if dica else f"{categorias[i]}: {fmt_y(valores[i])}"
        svg.append(f'<circle class="ponto" cx="{x:.1f}" cy="{y:.1f}" r="4" style="fill: var({cor})"/>'
                   f'<rect class="alvo" x="{x - passo / 2:.1f}" y="0" width="{passo:.1f}" height="{altura}" data-dica="{e(texto)}"/>')
        if n <= 30 or i % 2 == 0:
            svg.append(f'<text class="eixo" x="{x:.1f}" y="{altura + 16}" text-anchor="middle">{e(rotulo_x(categorias[i]))}</text>')
    for i, rot in (marcas_x or {}).items():
        x = esq + i * passo
        svg.append(f'<line class="marco" x1="{x:.1f}" x2="{x:.1f}" y1="-6" y2="{altura}"/>'
                   f'<text class="eixo forte" x="{x + 4:.1f}" y="2">{e(rot)}</text>')
    svg.append(f'<line class="base" x1="{esq}" x2="{largura}" y1="{altura}" y2="{altura}"/></g></svg>')
    return "".join(svg)


def linhas(categorias: List[str], series: List[tuple], titulo: str, fmt_y: Callable = pct, altura: int = 230,
           rotulo_x: Callable = str, marcas_x: Dict[int, str] = None, minimo: float = 0.0) -> str:
    """Várias séries no mesmo eixo. series = [(nome, var_cor, [valores])]. Valores None quebram a linha."""
    n = len(categorias)
    largura, esq = max(640, n * 34 + 70), 64
    todos = [v for _, _, vs in series for v in vs if v is not None]
    topo = _teto(max(todos) * 1.08)
    base = minimo if minimo is not None else 0.0
    passo = (largura - esq - 10) / n
    y_de = lambda v: altura - (v - base) / (topo - base) * altura  # noqa: E731
    svg = [f'<svg class="grafico" viewBox="0 0 {largura} {altura + 46}" role="img" aria-label="{e(titulo)}">',
           f'<g transform="translate(0,10)">{_eixo_y(base, topo, altura, esq, largura, fmt_y)}']
    for nome, cor, vs in series:
        seg, partes = [], []
        for i, v in enumerate(vs):
            if v is None:
                if seg:
                    partes.append(seg)
                seg = []
                continue
            seg.append((esq + i * passo + passo / 2, y_de(v), i, v))
        if seg:
            partes.append(seg)
        for p in partes:
            caminho = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}" for k, (x, y, _, _) in enumerate(p))
            svg.append(f'<path class="serie-linha" d="{caminho}" style="stroke: var({cor})"/>')
            for x, y, i, v in p:
                svg.append(f'<circle class="ponto marca" cx="{x:.1f}" cy="{y:.1f}" r="4" style="fill: var({cor})" '
                           f'data-dica="{e(nome)} · {e(rotulo_x(categorias[i]))}: {fmt_y(v)}"/>')
    for i, c in enumerate(categorias):
        if n <= 30 or i % 2 == 0:
            svg.append(f'<text class="eixo" x="{esq + i * passo + passo / 2:.1f}" y="{altura + 16}" text-anchor="middle">{e(rotulo_x(c))}</text>')
    for i, rot in (marcas_x or {}).items():
        x = esq + i * passo
        svg.append(f'<line class="marco" x1="{x:.1f}" x2="{x:.1f}" y1="-6" y2="{altura}"/>'
                   f'<text class="eixo forte" x="{x + 4:.1f}" y="2">{e(rot)}</text>')
    svg.append(f'<line class="base" x1="{esq}" x2="{largura}" y1="{altura}" y2="{altura}"/></g></svg>')
    return "".join(svg)


def heatmap(linhas_: List[str], colunas: List[str], valor: Callable, titulo: str,
            rotulo_col: Callable = str, fmt: Callable = pct, marcas_col: Dict[int, str] = None) -> str:
    """valor(i_linha, j_coluna) -> float em [0, 1] ou None. Escala sequencial azul de um tom."""
    cw, ch, esq, topo = 34, 22, 150, 30
    largura, altura = esq + cw * len(colunas) + 10, topo + ch * len(linhas_) + 10
    svg = [f'<svg class="grafico" viewBox="0 0 {largura} {altura}" role="img" aria-label="{e(titulo)}">']
    for j, c in enumerate(colunas):
        svg.append(f'<text class="eixo" x="{esq + j * cw + cw / 2}" y="{topo - 8}" text-anchor="middle">{e(rotulo_col(c))}</text>')
    for i, l in enumerate(linhas_):
        y = topo + i * ch
        svg.append(f'<text class="eixo" x="{esq - 8}" y="{y + ch / 2 + 4}" text-anchor="end">{e(l)}</text>')
        for j, c in enumerate(colunas):
            v = valor(i, j)
            if v is None:
                cor, txt = "var(--vazio)", f"{l} · {rotulo_col(c)}: sem dado"
            else:
                cor = SEQ[min(len(SEQ) - 1, int(v * (len(SEQ) - 1) + 0.5))] if v > 0 else "var(--zero)"
                txt = f"{l} · {rotulo_col(c)}: {fmt(v)}"
            svg.append(f'<rect class="marca" x="{esq + j * cw + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" '
                       f'rx="2" style="fill: {cor}" data-dica="{e(txt)}"/>')
    for j, rot in (marcas_col or {}).items():
        x = esq + j * cw
        svg.append(f'<line class="marco" x1="{x}" x2="{x}" y1="{topo - 4}" y2="{altura - 10}"/>')
    svg.append("</svg>")
    return "".join(svg)


def escala_sequencial(rotulo_esq="0%", rotulo_dir="100%") -> str:
    blocos = "".join(f'<i style="background:{c}"></i>' for c in SEQ)
    return f'<div class="escala"><span>{rotulo_esq}</span>{blocos}<span>{rotulo_dir}</span></div>'


def barras_horizontais(rotulos: List[str], valores: List[float], titulo: str, fmt: Callable = pct,
                       maximo: float = None, cor: str = "--serie-1", dicas: List[str] = None) -> str:
    esq, alt, largura = 300, 20, 760
    maximo = maximo or _teto(max(valores))
    altura = alt * len(rotulos) + 30
    util = largura - esq - 70
    svg = [f'<svg class="grafico" viewBox="0 0 {largura} {altura}" role="img" aria-label="{e(titulo)}">']
    for i, (r, v) in enumerate(zip(rotulos, valores)):
        y = 6 + i * alt
        w = max((v or 0) / maximo * util, 0.5)
        dica = dicas[i] if dicas else f"{r}: {fmt(v)}"
        svg.append(f'<text class="eixo" x="{esq - 8}" y="{y + 13}" text-anchor="end">{e(r)}</text>'
                   f'<rect class="marca" x="{esq}" y="{y + 2}" width="{w:.1f}" height="{alt - 6}" rx="2" '
                   f'style="fill: var({cor})" data-dica="{e(dica)}"/>'
                   f'<text class="valor" x="{esq + w + 6:.1f}" y="{y + 13}">{fmt(v)}</text>')
    svg.append(f'<line class="base" x1="{esq}" x2="{esq}" y1="2" y2="{altura - 24}"/></svg>')
    return "".join(svg)


# ---------------------------------------------------------------------------
# Página
# ---------------------------------------------------------------------------

def pagina(titulo: str, subtitulo: str, secoes: List[tuple]) -> str:
    """secoes = [(id, título, html)] -> documento completo com sumário."""
    sumario = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t, _ in secoes)
    corpo = "".join(f'<section id="{i}"><h2>{t}</h2>{h}</section>' for i, t, h in secoes)
    return PAGINA.replace("%TITULO%", e(titulo)).replace("%SUBTITULO%", subtitulo) \
                 .replace("%SUMARIO%", sumario).replace("%CORPO%", corpo)


_VARS_CLARO = "".join(f"--serie-{i + 1}: {c}; " for i, c in enumerate(SERIES_CLARO))
_VARS_ESCURO = "".join(f"--serie-{i + 1}: {c}; " for i, c in enumerate(SERIES_ESCURO))

PAGINA = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%TITULO%</title>
<style>
:root {
  color-scheme: light;
  --pagina: #f9f9f7; --superficie: #fcfcfb; --tinta: #0b0b0b; --tinta-2: #52514e; --muda: #898781;
  --grade: #e1e0d9; --base: #c3c2b7; --borda: rgba(11,11,11,0.10); --vazio: #f0efec; --zero: #eef3fa;
  --alerta-fundo: #fff4e6; --alerta-borda: #e8590c; --ok-fundo: #ebfbee; --ok-borda: #2b8a3e;
  """ + _VARS_CLARO + """
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --pagina: #0d0d0d; --superficie: #1a1a19; --tinta: #f0efec; --tinta-2: #c3c2b7; --muda: #898781;
    --grade: #2c2c2a; --base: #383835; --borda: rgba(255,255,255,0.10); --vazio: #262624; --zero: #1f2a38;
    --alerta-fundo: #3a2a1a; --alerta-borda: #f08c4b; --ok-fundo: #17331d; --ok-borda: #51cf66;
    """ + _VARS_ESCURO + """
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --pagina: #0d0d0d; --superficie: #1a1a19; --tinta: #f0efec; --tinta-2: #c3c2b7; --muda: #898781;
  --grade: #2c2c2a; --base: #383835; --borda: rgba(255,255,255,0.10); --vazio: #262624; --zero: #1f2a38;
  --alerta-fundo: #3a2a1a; --alerta-borda: #f08c4b; --ok-fundo: #17331d; --ok-borda: #51cf66;
  """ + _VARS_ESCURO + """
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--pagina); color: var(--tinta);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
.topo { padding: 28px 16px 8px; max-width: 1180px; margin: 0 auto; }
.topo h1 { font-size: 28px; margin: 0 0 6px; line-height: 1.2; }
.topo p { margin: 0; color: var(--tinta-2); }
.topo button { float: right; font: inherit; font-size: 13px; background: var(--superficie); color: var(--tinta);
  border: 1px solid var(--borda); border-radius: 6px; padding: 4px 10px; cursor: pointer; }
nav { max-width: 1180px; margin: 12px auto 0; padding: 0 16px; }
nav ol { columns: 2; column-gap: 32px; margin: 0; padding: 12px 16px 12px 36px; background: var(--superficie);
  border: 1px solid var(--borda); border-radius: 10px; font-size: 14px; }
nav a { color: var(--tinta); }
main { max-width: 1180px; margin: 0 auto; padding: 0 16px 60px; }
section { margin-top: 36px; }
h2 { font-size: 22px; margin: 0 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--borda); }
h3 { font-size: 17px; margin: 22px 0 6px; }
h4 { font-size: 15px; margin: 16px 0 4px; }
p, li { color: var(--tinta); max-width: 980px; }
.sub { color: var(--tinta-2); font-size: 13.5px; }
code { font-size: 13px; background: var(--vazio); padding: 1px 4px; border-radius: 4px; }
.cartoes { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 12px 0; }
.cartao { background: var(--superficie); border: 1px solid var(--borda); border-radius: 10px; padding: 12px 14px; }
.cartao .rotulo { font-size: 12.5px; color: var(--tinta-2); }
.cartao .valor { font-size: 24px; font-weight: 600; margin: 2px 0; }
.cartao .nota { font-size: 12px; color: var(--muda); }
.figura { background: var(--superficie); border: 1px solid var(--borda); border-radius: 10px; padding: 14px; margin: 12px 0; }
.figura h4 { margin: 0 0 2px; }
.figura .sub { margin: 0 0 8px; }
.grafico { width: 100%; height: auto; display: block; }
.grade { stroke: var(--grade); stroke-width: 1; }
.base { stroke: var(--base); stroke-width: 1; }
.marco { stroke: var(--tinta-2); stroke-width: 1; stroke-dasharray: 3 3; }
.eixo { font-size: 11px; fill: var(--muda); font-variant-numeric: tabular-nums; }
.eixo.forte { fill: var(--tinta-2); font-weight: 600; }
.valor { font-size: 11px; fill: var(--tinta-2); font-variant-numeric: tabular-nums; }
.serie-linha { fill: none; stroke-width: 2; }
.ponto { stroke: var(--superficie); stroke-width: 2; }
.alvo { fill: transparent; }
.marca:hover { stroke: var(--tinta); stroke-width: 1.5; }
.legenda { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: var(--tinta-2); margin: 4px 0 8px; }
.legenda i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.escala { display: flex; align-items: center; gap: 2px; font-size: 12px; color: var(--muda); margin: 6px 0; }
.escala i { width: 22px; height: 10px; display: inline-block; }
.escala span { margin: 0 6px; }
.tabela-rolagem { overflow-x: auto; margin: 8px 0; border: 1px solid var(--borda); border-radius: 8px; background: var(--superficie); }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th { position: sticky; top: 0; background: var(--superficie); text-align: left; font-weight: 600;
  color: var(--tinta-2); border-bottom: 1px solid var(--base); padding: 6px 8px; white-space: nowrap; }
td { padding: 5px 8px; border-bottom: 1px solid var(--grade); vertical-align: top; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
table.compacta td, table.compacta th { padding: 3px 6px; font-size: 12.5px; }
.busca { font: inherit; font-size: 13px; padding: 6px 10px; width: min(420px, 100%); border-radius: 6px;
  border: 1px solid var(--borda); background: var(--superficie); color: var(--tinta); margin-top: 6px; }
details { background: var(--superficie); border: 1px solid var(--borda); border-radius: 10px; margin: 10px 0; }
details > summary { cursor: pointer; padding: 10px 14px; font-weight: 600; }
details > div { padding: 0 14px 12px; }
.caixa { border-left: 4px solid var(--alerta-borda); background: var(--alerta-fundo); padding: 10px 14px;
  border-radius: 6px; margin: 10px 0; }
.caixa.ok { border-color: var(--ok-borda); background: var(--ok-fundo); }
.caixa p { margin: 4px 0; }
.etq { display: inline-block; font-size: 11.5px; padding: 0 6px; border-radius: 4px; border: 1px solid var(--borda);
  color: var(--tinta-2); white-space: nowrap; }
.barra-pct { display: inline-block; height: 8px; background: var(--serie-1); border-radius: 2px; vertical-align: middle; }
#dica { position: fixed; pointer-events: none; z-index: 10; background: var(--tinta); color: var(--pagina);
  font-size: 12.5px; padding: 5px 8px; border-radius: 6px; max-width: 360px; display: none; }
@media (max-width: 700px) { nav ol { columns: 1; } .topo h1 { font-size: 23px; } }
@media print { .topo button, .busca { display: none; } details { break-inside: avoid; } details:not([open]) > div { display: block; } }
</style>
</head>
<body>
<div class="topo">
  <button id="tema" type="button">Alternar tema</button>
  <h1>%TITULO%</h1>
  <p>%SUBTITULO%</p>
</div>
<nav><ol>%SUMARIO%</ol></nav>
<main>%CORPO%</main>
<div id="dica" role="tooltip"></div>
<script>
const dica = document.getElementById('dica');
document.addEventListener('mousemove', ev => {
  const alvo = ev.target.closest('[data-dica]');
  if (!alvo) { dica.style.display = 'none'; return; }
  dica.textContent = alvo.dataset.dica;
  dica.style.display = 'block';
  const x = Math.min(ev.clientX + 14, innerWidth - dica.offsetWidth - 8);
  const y = ev.clientY + 16 + dica.offsetHeight > innerHeight ? ev.clientY - dica.offsetHeight - 10 : ev.clientY + 16;
  dica.style.left = x + 'px'; dica.style.top = y + 'px';
});
document.querySelectorAll('.busca').forEach(campo => {
  campo.addEventListener('input', () => {
    const termo = campo.value.trim().toLowerCase();
    document.querySelectorAll('#' + campo.dataset.alvo + ' tbody tr').forEach(tr => {
      tr.style.display = !termo || tr.textContent.toLowerCase().includes(termo) ? '' : 'none';
    });
  });
});
document.getElementById('tema').addEventListener('click', () => {
  const r = document.documentElement;
  const escuro = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  r.dataset.theme = escuro ? 'light' : 'dark';
});
</script>
</body>
</html>
"""
