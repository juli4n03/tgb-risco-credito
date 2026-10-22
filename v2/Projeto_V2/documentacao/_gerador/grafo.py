"""
Grafo de uma fase do pipeline: uma especificação, duas saídas.

    Grafo(...).html(caminho)        -> página HTML autocontida (SVG + painel de detalhes, tema claro/escuro)
    Grafo(...).excalidraw(caminho)  -> arquivo .excalidraw (abrir em https://excalidraw.com)

A especificação é declarada em colunas (da esquerda para a direita). Cada coluna é uma lista de
nós ou de grupos (um grupo é uma moldura com vários nós, como as 17 tabelas bronze). Arestas
ligam nós ou grupos: `dep` = dependência entre tasks (linha cheia), `dado` = leitura/escrita
(tracejada).
"""

import html
import json
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

# Cores por tipo de nó: (preenchimento claro, borda clara, preenchimento escuro, borda escura)
TIPOS = {
    "fonte":      ("#e9ecef", "#868e96", "#2c2e33", "#868e96", "Fonte de dados"),
    "config":     ("#fff4e6", "#e8590c", "#3a2a1a", "#f08c4b", "Configuração / código"),
    "task":       ("#d0ebff", "#1c7ed6", "#1b2f45", "#4dabf7", "Task do Job (notebook)"),
    "pipeline":   ("#e5dbff", "#7048e8", "#2a2347", "#9775fa", "Pipeline declarativo"),
    "bronze":     ("#ffd8a8", "#d9480f", "#3d2614", "#ff922b", "Tabela bronze"),
    "silver":     ("#dee2e6", "#495057", "#30343a", "#adb5bd", "Tabela silver"),
    "gold":       ("#fff3bf", "#f08c00", "#3a3215", "#fcc419", "Tabela gold"),
    "relatorio":  ("#e3fafc", "#0c8599", "#163338", "#3bc9db", "Tabela de relatório"),
    "resultado":  ("#d3f9d8", "#2b8a3e", "#17331d", "#51cf66", "Resultado verificado"),
    "alerta":     ("#ffe3e3", "#c92a2a", "#3d1d1d", "#ff6b6b", "Achado / ponto de atenção"),
}

LARGURA_COL = 300
ESPACO_COL = 90
MARGEM = 40
TOPO = 70
ESPACO_NO = 16
ALT_TITULO = 26
ALT_LINHA = 17
PAD_GRUPO = 14
ALT_TITULO_GRUPO = 30


@dataclass
class No:
    id: str
    titulo: str
    linhas: List[str] = field(default_factory=list)
    tipo: str = "task"
    detalhe: str = ""          # HTML mostrado no painel lateral
    # preenchidos pelo layout
    x: float = 0
    y: float = 0
    w: float = 0
    h: float = 0


@dataclass
class Grupo:
    id: str
    titulo: str
    nos: List[No]
    tipo: str = "bronze"
    detalhe: str = ""
    x: float = 0
    y: float = 0
    w: float = 0
    h: float = 0


@dataclass
class Aresta:
    origem: str
    destino: str
    estilo: str = "dado"       # "dep" | "dado"
    rotulo: str = ""


Item = Union[No, Grupo]


class Grafo:
    def __init__(self, titulo: str, subtitulo: str, colunas: List[Tuple[str, List[Item]]],
                 arestas: List[Aresta], rodape: str = ""):
        self.titulo = titulo
        self.subtitulo = subtitulo
        self.colunas = colunas
        self.arestas = arestas
        self.rodape = rodape
        self.itens: Dict[str, Item] = {}
        self._layout()

    # ------------------------------------------------------------------ layout
    @staticmethod
    def _altura_no(no: No) -> float:
        return ALT_TITULO + ALT_LINHA * len(no.linhas) + 12

    def _layout(self):
        self.altura = 0
        for c, (_, itens) in enumerate(self.colunas):
            x = MARGEM + c * (LARGURA_COL + ESPACO_COL)
            y = TOPO + 40
            for item in itens:
                if isinstance(item, Grupo):
                    item.x, item.y, item.w = x, y, LARGURA_COL
                    yy = y + ALT_TITULO_GRUPO
                    for no in item.nos:
                        no.x, no.y = x + PAD_GRUPO, yy
                        no.w, no.h = LARGURA_COL - 2 * PAD_GRUPO, self._altura_no(no)
                        yy += no.h + 8
                        self.itens[no.id] = no
                    item.h = yy - y + PAD_GRUPO - 8
                    y += item.h + ESPACO_NO
                else:
                    item.x, item.y, item.w, item.h = x, y, LARGURA_COL, self._altura_no(item)
                    y += item.h + ESPACO_NO
                self.itens[item.id] = item
            self.altura = max(self.altura, y)
        self.largura = MARGEM * 2 + len(self.colunas) * LARGURA_COL + (len(self.colunas) - 1) * ESPACO_COL
        self.altura += MARGEM

    def _pontos(self, a: Aresta) -> List[Tuple[float, float]]:
        o, d = self.itens[a.origem], self.itens[a.destino]
        if abs(o.x - d.x) < 1:  # mesma coluna: de baixo para cima (ou de cima para baixo)
            if d.y > o.y:
                return [(o.x + o.w / 2, o.y + o.h), (d.x + d.w / 2, d.y)]
            return [(o.x + o.w / 2, o.y), (d.x + d.w / 2, d.y + d.h)]
        if d.x > o.x:
            return [(o.x + o.w, o.y + min(o.h / 2, 40)), (d.x, d.y + min(d.h / 2, 40))]
        return [(o.x, o.y + min(o.h / 2, 40)), (d.x + d.w, d.y + min(d.h / 2, 40))]

    # ------------------------------------------------------------------ HTML
    def html(self, caminho: str):
        e = html.escape
        partes = []
        for a in self.arestas:
            (x1, y1), (x2, y2) = self._pontos(a)
            if abs(x1 - x2) < 1:
                d = f"M{x1},{y1} L{x2},{y2}"
            else:
                mx = (x1 + x2) / 2
                d = f"M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}"
            cls = "aresta dep" if a.estilo == "dep" else "aresta dado"
            partes.append(f'<path class="{cls}" data-o="{a.origem}" data-d="{a.destino}" d="{d}" marker-end="url(#seta-{a.estilo})"/>')
            if a.rotulo:
                if abs(x1 - x2) < 1:   # seta vertical curta: rótulo ao lado, não em cima da ponta
                    partes.append(f'<text class="rotulo-aresta" x="{x1 + 10}" y="{(y1 + y2) / 2 + 4}">{e(a.rotulo)}</text>')
                else:
                    partes.append(f'<text class="rotulo-aresta" x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 - 6}" '
                                  f'text-anchor="middle">{e(a.rotulo)}</text>')

        def caixa(item, grupo=False):
            classe = "grupo" if grupo else "no"
            s = [f'<g class="{classe} t-{item.tipo}" data-id="{item.id}" tabindex="0" role="button" aria-label="{e(item.titulo)}">']
            s.append(f'<rect x="{item.x}" y="{item.y}" width="{item.w}" height="{item.h}" rx="8"/>')
            ty = item.y + (20 if not grupo else 21)
            s.append(f'<text class="titulo" x="{item.x + 12}" y="{ty}">{e(item.titulo)}</text>')
            if not grupo:
                for i, linha in enumerate(item.linhas):
                    s.append(f'<text class="linha" x="{item.x + 12}" y="{item.y + ALT_TITULO + 13 + i * ALT_LINHA}">{e(linha)}</text>')
            s.append("</g>")
            return "".join(s)

        nos = []
        for _, itens in self.colunas:
            for item in itens:
                if isinstance(item, Grupo):
                    nos.append(caixa(item, grupo=True))
                    nos += [caixa(n) for n in item.nos]
                else:
                    nos.append(caixa(item))

        cabecalhos = "".join(
            f'<text class="cab-col" x="{MARGEM + c * (LARGURA_COL + ESPACO_COL)}" y="{TOPO + 18}">{e(t)}</text>'
            for c, (t, _) in enumerate(self.colunas)
        )
        detalhes = {i: {"titulo": it.titulo, "tipo": TIPOS[it.tipo][4], "html": it.detalhe or ""}
                    for i, it in self.itens.items()}
        legenda = "".join(
            f'<span class="leg"><i class="t-{k}"></i>{e(v[4])}</span>'
            for k, v in TIPOS.items() if any(it.tipo == k for it in self.itens.values())
        )
        def regras(prefixo, i_fill, i_stroke):
            return "\n".join(
                f"{prefixo}.t-{k} > rect, {prefixo}i.t-{k} "
                f"{{ fill: {v[i_fill]}; stroke: {v[i_stroke]}; background: {v[i_fill]}; border-color: {v[i_stroke]}; }}"
                for k, v in TIPOS.items()
            )

        css_tipos = regras("", 0, 1)
        css_tipos_escuro = (
            "@media (prefers-color-scheme: dark) {\n"
            + regras(':root:not([data-theme="light"]) ', 2, 3)
            + "\n}\n" + regras(':root[data-theme="dark"] ', 2, 3)
        )

        pagina = PAGINA.format(
            titulo=e(self.titulo), subtitulo=self.subtitulo, legenda=legenda,
            largura=self.largura, altura=self.altura, cabecalhos=cabecalhos,
            arestas="".join(partes), nos="".join(nos), rodape=self.rodape,
            detalhes=json.dumps(detalhes, ensure_ascii=False).replace("</", "<\\/"),
            css_tipos=css_tipos, css_tipos_escuro=css_tipos_escuro,
        )
        with open(caminho, "w", encoding="utf-8") as f:
            f.write(pagina)

    # ------------------------------------------------------------------ Excalidraw
    def excalidraw(self, caminho: str):
        rnd = random.Random(42)
        elementos = []

        def base(id_, tipo, x, y, w, h, **extra):
            el = {
                "id": id_, "type": tipo, "x": round(x, 1), "y": round(y, 1), "width": round(w, 1), "height": round(h, 1),
                "angle": 0, "strokeColor": "#1e1e1e", "backgroundColor": "transparent", "fillStyle": "solid",
                "strokeWidth": 1, "strokeStyle": "solid", "roughness": 1, "opacity": 100, "groupIds": [],
                "frameId": None, "roundness": None, "seed": rnd.randint(1, 2**31 - 1), "version": 1,
                "versionNonce": rnd.randint(1, 2**31 - 1), "isDeleted": False, "boundElements": [],
                "updated": 1, "link": None, "locked": False,
            }
            el.update(extra)
            return el

        def texto(id_, x, y, w, conteudo, tamanho=14, container=None, cor="#1e1e1e", alinhamento="left"):
            n = conteudo.count("\n") + 1
            return base(id_, "text", x, y, w, n * tamanho * 1.25, strokeColor=cor, text=conteudo,
                        originalText=conteudo, fontSize=tamanho, fontFamily=2, textAlign=alinhamento,
                        verticalAlign="top", containerId=container, lineHeight=1.25, autoResize=True)

        ligacoes: Dict[str, list] = {}

        def caixa(item, grupo=False):
            fill, stroke = TIPOS[item.tipo][0], TIPOS[item.tipo][1]
            ret = base(item.id, "rectangle", item.x, item.y, item.w, item.h,
                       strokeColor=stroke, backgroundColor=fill if not grupo else "transparent",
                       strokeWidth=2 if not grupo else 1, strokeStyle="solid" if not grupo else "dashed",
                       roundness={"type": 3})
            elementos.append(ret)
            ligacoes[item.id] = ret["boundElements"]
            if grupo:
                elementos.append(texto(f"tx-{item.id}", item.x + 12, item.y + 8, item.w - 24, item.titulo, 16, cor=stroke))
            else:
                conteudo = item.titulo + ("\n" + "\n".join(item.linhas) if item.linhas else "")
                t = texto(f"tx-{item.id}", item.x + 10, item.y + 6, item.w - 20, conteudo, 13, container=item.id)
                ret["boundElements"].append({"type": "text", "id": t["id"]})
                elementos.append(t)

        elementos.append(texto("titulo", MARGEM, 10, self.largura - 2 * MARGEM, self.titulo, 28))
        elementos.append(texto("subtitulo", MARGEM, 48, self.largura - 2 * MARGEM,
                               _sem_tags(self.subtitulo), 14, cor="#495057"))
        for c, (t, itens) in enumerate(self.colunas):
            elementos.append(texto(f"col-{c}", MARGEM + c * (LARGURA_COL + ESPACO_COL), TOPO + 4, LARGURA_COL, t, 18, cor="#495057"))
            for item in itens:
                if isinstance(item, Grupo):
                    caixa(item, grupo=True)
                    for n in item.nos:
                        caixa(n)
                else:
                    caixa(item)

        for i, a in enumerate(self.arestas):
            (x1, y1), (x2, y2) = self._pontos(a)
            id_ = f"seta-{i}"
            seta = base(id_, "arrow", x1, y1, x2 - x1, y2 - y1,
                        strokeColor="#1c7ed6" if a.estilo == "dep" else "#868e96",
                        strokeWidth=2 if a.estilo == "dep" else 1,
                        strokeStyle="solid" if a.estilo == "dep" else "dashed",
                        roundness={"type": 2}, points=[[0, 0], [round(x2 - x1, 1), round(y2 - y1, 1)]],
                        lastCommittedPoint=None, startArrowhead=None, endArrowhead="arrow",
                        startBinding={"elementId": a.origem, "focus": 0, "gap": 2},
                        endBinding={"elementId": a.destino, "focus": 0, "gap": 2})
            elementos.append(seta)
            ligacoes[a.origem].append({"type": "arrow", "id": id_})
            ligacoes[a.destino].append({"type": "arrow", "id": id_})
            if a.rotulo:
                if abs(x1 - x2) < 1:
                    elementos.append(texto(f"rot-{i}", x1 + 8, (y1 + y2) / 2 - 7, 120, a.rotulo, 11, cor="#495057"))
                else:
                    elementos.append(texto(f"rot-{i}", (x1 + x2) / 2 - 60, (y1 + y2) / 2 - 18, 120, a.rotulo, 11,
                                           cor="#495057", alinhamento="center"))

        if self.rodape:
            elementos.append(texto("rodape", MARGEM, self.altura, self.largura - 2 * MARGEM, _sem_tags(self.rodape), 12, cor="#495057"))

        doc = {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com",
               "elements": elementos, "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None}, "files": {}}
        with open(caminho, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)


def _sem_tags(s: str) -> str:
    import re
    return html.unescape(re.sub(r"<[^>]+>", "", s))


PAGINA = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{titulo}</title>
<style>
:root {{
  color-scheme: light;
  --pagina: #f9f9f7; --superficie: #fcfcfb; --tinta: #0b0b0b; --tinta-2: #52514e; --muda: #898781;
  --borda: rgba(11,11,11,0.10); --aresta: #898781; --dep: #1c7ed6; --destaque: #e8590c;
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) {{
    color-scheme: dark;
    --pagina: #0d0d0d; --superficie: #1a1a19; --tinta: #f0efec; --tinta-2: #c3c2b7; --muda: #898781;
    --borda: rgba(255,255,255,0.10); --aresta: #6f6e69; --dep: #4dabf7; --destaque: #ff922b;
  }}
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --pagina: #0d0d0d; --superficie: #1a1a19; --tinta: #f0efec; --tinta-2: #c3c2b7; --muda: #898781;
  --borda: rgba(255,255,255,0.10); --aresta: #6f6e69; --dep: #4dabf7; --destaque: #ff922b;
}}
{css_tipos}
{css_tipos_escuro}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--pagina); color: var(--tinta);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }}
header {{ padding: 20px 24px 8px; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }}
header p {{ margin: 0; color: var(--tinta-2); max-width: 1100px; }}
.barra {{ display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; padding: 10px 24px; }}
.leg {{ display: inline-flex; align-items: center; gap: 6px; color: var(--tinta-2); font-size: 12.5px; }}
.leg i {{ width: 14px; height: 14px; border-radius: 3px; border: 1.5px solid; display: inline-block; }}
.leg svg {{ vertical-align: middle; }}
button {{ font: inherit; font-size: 12.5px; background: var(--superficie); color: var(--tinta);
  border: 1px solid var(--borda); border-radius: 6px; padding: 4px 10px; cursor: pointer; }}
.layout {{ display: grid; grid-template-columns: minmax(0, 1fr) 380px; gap: 0; border-top: 1px solid var(--borda); }}
.tela {{ overflow: auto; height: calc(100vh - 150px); background: var(--superficie); }}
.tela svg {{ display: block; }}
aside {{ border-left: 1px solid var(--borda); padding: 16px 20px; overflow: auto; height: calc(100vh - 150px);
  background: var(--pagina); }}
aside h2 {{ font-size: 17px; margin: 0 0 2px; }}
aside .tipo {{ color: var(--muda); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; margin-bottom: 10px; }}
aside table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; margin: 8px 0; }}
aside th, aside td {{ text-align: left; padding: 3px 6px; border-bottom: 1px solid var(--borda); vertical-align: top; }}
aside td.n, aside th.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
aside code {{ font-size: 12px; }}
aside ul {{ padding-left: 18px; }}
.vazio {{ color: var(--muda); }}
.no, .grupo {{ cursor: pointer; }}
.no > rect {{ stroke-width: 1.5; }}
.grupo > rect {{ fill-opacity: .25; stroke-dasharray: 6 4; stroke-width: 1.2; }}
.no:hover > rect, .no:focus > rect, .no.ativo > rect {{ stroke-width: 3; }}
.grupo.ativo > rect {{ stroke-width: 2.5; }}
.titulo {{ font-weight: 600; font-size: 13.5px; fill: var(--tinta); }}
.grupo .titulo {{ font-size: 14px; }}
.linha {{ font-size: 12px; fill: var(--tinta-2); font-variant-numeric: tabular-nums; }}
.cab-col {{ font-size: 13px; font-weight: 600; fill: var(--muda); text-transform: uppercase; letter-spacing: .05em; }}
.aresta {{ fill: none; stroke: var(--aresta); stroke-width: 1.3; }}
.aresta.dado {{ stroke-dasharray: 5 4; }}
.aresta.dep {{ stroke: var(--dep); stroke-width: 2; }}
.aresta.ativa {{ stroke: var(--destaque); stroke-width: 2.6; }}
.rotulo-aresta {{ font-size: 11px; fill: var(--muda); paint-order: stroke; stroke: var(--superficie); stroke-width: 4px; }}
.apagado {{ opacity: .25; }}
footer {{ padding: 10px 24px 18px; color: var(--muda); font-size: 12px; }}
@media (max-width: 900px) {{
  .layout {{ grid-template-columns: 1fr; }}
  .tela, aside {{ height: auto; max-height: 70vh; }}
  aside {{ border-left: 0; border-top: 1px solid var(--borda); }}
}}
</style>
</head>
<body>
<header>
  <h1>{titulo}</h1>
  <p>{subtitulo}</p>
</header>
<div class="barra">
  {legenda}
  <span class="leg"><svg width="34" height="10"><line x1="0" y1="5" x2="34" y2="5" stroke="var(--dep)" stroke-width="2"/></svg>dependência entre tasks</span>
  <span class="leg"><svg width="34" height="10"><line x1="0" y1="5" x2="34" y2="5" stroke="var(--aresta)" stroke-width="1.3" stroke-dasharray="5 4"/></svg>leitura / escrita de dados</span>
  <button id="ajustar" type="button">Ajustar à tela</button>
  <button id="tema" type="button">Alternar tema</button>
</div>
<div class="layout">
  <div class="tela" id="tela">
    <svg id="svg" width="{largura}" height="{altura}" viewBox="0 0 {largura} {altura}" role="img" aria-label="{titulo}">
      <defs>
        <marker id="seta-dado" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--aresta)"/></marker>
        <marker id="seta-dep" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--dep)"/></marker>
      </defs>
      {cabecalhos}
      <g id="arestas">{arestas}</g>
      <g id="nos">{nos}</g>
    </svg>
  </div>
  <aside id="painel" aria-live="polite">
    <h2>Clique num elemento</h2>
    <div class="tipo">detalhes</div>
    <p class="vazio">Cada caixa do grafo tem uma explicação: o que lê, o que grava, a lógica e os números
    medidos no workspace. As arestas do elemento selecionado ficam destacadas.</p>
  </aside>
</div>
<footer>{rodape}</footer>
<script>
const DETALHES = {detalhes};
const painel = document.getElementById('painel');
function selecionar(id) {{
  document.querySelectorAll('.ativo').forEach(n => n.classList.remove('ativo'));
  document.querySelectorAll('.aresta').forEach(a => {{
    const liga = a.dataset.o === id || a.dataset.d === id;
    a.classList.toggle('ativa', liga);
    a.classList.toggle('apagado', !liga);
  }});
  const g = document.querySelector('[data-id="' + id + '"]');
  if (g) g.classList.add('ativo');
  const d = DETALHES[id];
  painel.innerHTML = '<h2></h2><div class="tipo"></div><div class="corpo"></div>';
  painel.querySelector('h2').textContent = d.titulo;
  painel.querySelector('.tipo').textContent = d.tipo;
  painel.querySelector('.corpo').innerHTML = d.html || '<p class="vazio">Sem detalhes adicionais.</p>';
}}
document.querySelectorAll('.no, .grupo').forEach(g => {{
  g.addEventListener('click', ev => {{ ev.stopPropagation(); selecionar(g.dataset.id); }});
  g.addEventListener('keydown', ev => {{ if (ev.key === 'Enter' || ev.key === ' ') {{ ev.preventDefault(); selecionar(g.dataset.id); }} }});
}});
const svg = document.getElementById('svg');
let ajustado = false;
document.getElementById('ajustar').addEventListener('click', () => {{
  ajustado = !ajustado;
  svg.setAttribute('width', ajustado ? '100%' : '{largura}');
  svg.setAttribute('height', ajustado ? 'auto' : '{altura}');
  document.getElementById('ajustar').textContent = ajustado ? 'Tamanho real' : 'Ajustar à tela';
}});
document.getElementById('tema').addEventListener('click', () => {{
  const r = document.documentElement;
  const escuroAgora = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  r.dataset.theme = escuroAgora ? 'light' : 'dark';
}});
</script>
</body>
</html>
"""
