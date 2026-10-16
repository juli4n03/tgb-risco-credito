"""Testa a logica pura da biblioteca contra nomes de colunas reais do workspace."""
import re
from pathlib import Path

# --- copia das partes puras da lib (sem dependencia de pyspark) ---
COLUNAS_CHAVE = ["case_id", "num_group1", "num_group2", "date_decision"]
REGRAS_NPL = {"P": "numericas", "A": "numericas", "T": "numericas",
              "D": "datas", "M": "categoricas", "L": "categoricas"}


def mapear_colunas_npl(colunas, modo="bruto"):
    grupos = {"numericas": [], "categoricas": [], "datas": [], "outras": []}
    padrao = re.compile(r"_\d+([PADTML])$") if modo == "bruto" else re.compile(r"_\d+([PADTML])_")
    for coluna in colunas:
        if coluna in COLUNAS_CHAVE:
            grupos["outras"].append(coluna)
            continue
        m = padrao.search(coluna)
        grupos[REGRAS_NPL[m.group(1)]].append(coluna) if m else grupos["outras"].append(coluna)
    return grupos


# regex ANTIGO, para comparar
def mapear_antigo(colunas):
    grupos = {"numericas": [], "categoricas": [], "datas": [], "outras": []}
    padrao = re.compile(r"([PADTML])(\d|_|$)")
    for coluna in colunas:
        m = padrao.search(coluna)
        grupos[REGRAS_NPL[m.group(1)]].append(coluna) if m else grupos["outras"].append(coluna)
    return grupos


def _metricas_estagio2(nome_coluna):
    if nome_coluna.endswith(("_total_registros", "_num_categorias", "_sum")):
        return ["sum", "max"]
    if nome_coluna.endswith(("_stddev",)):
        return ["avg"]
    if nome_coluna.endswith(("_max_num_letras", "_min_num_letras")):
        return ["max", "min"]
    if nome_coluna.endswith(("_latest", "_less")):
        return ["max", "min"]
    if nome_coluna.endswith(("_amplitude", "_diff_recente", "_diff_antigo")):
        return ["max", "avg"]
    if nome_coluna.endswith("_moda"):
        return ["mode"]
    return ["avg", "max", "min"]


# ============ TESTE 1: classificacao de colunas brutas reais ============
# Static_agg e Static_CB_agg foram gravados CRUS, entao seus nomes sao os originais.
sch = Path(__file__).parent / "_schemas_referencia"
print("=" * 70)
print("TESTE 1 — classificacao NPL em colunas brutas reais")
print("=" * 70)

for arquivo in ["Static_agg.cols", "Static_CB_agg.cols"]:
    cols = [c.strip() for c in (sch / arquivo).read_text().splitlines() if c.strip()]
    novo = mapear_colunas_npl(cols, "bruto")
    antigo = mapear_antigo(cols)

    print(f"\n{arquivo}  ({len(cols)} colunas)")
    print(f"  {'tipo':<14}{'novo':>8}{'antigo':>8}")
    for t in ("numericas", "categoricas", "datas", "outras"):
        print(f"  {t:<14}{len(novo[t]):>8}{len(antigo[t]):>8}")

    perdidas = set(novo["outras"]) - set(antigo["outras"]) - set(COLUNAS_CHAVE)
    ganhas = set(antigo["outras"]) - set(novo["outras"])
    if perdidas:
        print(f"  regex novo joga em 'outras' (antigo classificava): {sorted(perdidas)}")
    if ganhas:
        print(f"  regex novo classifica (antigo jogava em outras): {sorted(ganhas)}")

    divergentes = []
    for t in ("numericas", "categoricas", "datas"):
        for c in novo[t]:
            for t2 in ("numericas", "categoricas", "datas"):
                if t2 != t and c in antigo[t2]:
                    divergentes.append((c, t2, t))
    if divergentes:
        print(f"  DIVERGENCIAS de classificacao ({len(divergentes)}):")
        for c, a, n in divergentes[:10]:
            print(f"    {c}: antigo={a} -> novo={n}")

# ============ TESTE 2: poda do estagio 2 ============
print()
print("=" * 70)
print("TESTE 2 — poda do estagio 2 (Credit_Bureau_A_2)")
print("=" * 70)

# Reconstroi o que o estagio 1 NOVO produziria para as 19 colunas brutas de a_2.
# Do schema atual sabemos: 8 numericas e 8 categoricas (48 unique_count / 6).
num_estagio1_novo = []
for i in range(8):
    c = f"col_num_{i}_1000P"
    num_estagio1_novo += [f"p_{c}_mean", f"p_{c}_max", f"p_{c}_min",
                          f"p_{c}_stddev", f"p_{c}_sum", f"p_{c}_median"]
for i in range(8):
    c = f"col_cat_{i}_1000M"
    num_estagio1_novo += [f"p_{c}_num_categorias", f"p_{c}_max_num_letras",
                          f"p_{c}_min_num_letras", f"p_{c}_moda"]
num_estagio1_novo.append("p_total_registros")

total_novo = sum(len(_metricas_estagio2(c)) for c in num_estagio1_novo)

# Versao antiga: estagio 1 = 7 metricas p/ numerica + 1 p/ categorica
antigo_estagio1 = 8 * 7 + 8 * 1  # 64 colunas
total_antigo = antigo_estagio1 * 6  # 6 metricas cegas no estagio 2

print(f"  Colunas brutas                     : 19 (16 uteis)")
print(f"  Estagio 1 — antigo                 : {antigo_estagio1}")
print(f"  Estagio 1 — novo                   : {len(num_estagio1_novo)}")
print(f"  Estagio 2 — antigo (6x cego)       : {total_antigo}")
print(f"  Estagio 2 — novo (podado por tipo) : {total_novo}")
print(f"  Reducao                            : {100 * (1 - total_novo / total_antigo):.1f}%")
print(f"  Real hoje no workspace             : 385 colunas (384 + case_id)")

# ============ TESTE 3: combinacoes sem sentido eliminadas ============
print()
print("=" * 70)
print("TESTE 3 — combinacoes sem sentido")
print("=" * 70)
gerados = []
for c in num_estagio1_novo:
    for m in _metricas_estagio2(c):
        rot = {"avg": "avg", "max": "max", "min": "min", "sum": "sum", "mode": "moda"}[m]
        gerados.append(f"{c}_{rot}_hist")

ruins = ["_stddev_sum_hist", "_stddev_max_hist", "_stddev_min_hist",
         "_median_std_hist", "_variance", "_sum_avg_hist", "_sum_min_hist"]
for padrao in ruins:
    n = sum(1 for g in gerados if g.endswith(padrao))
    status = "OK" if n == 0 else "AINDA PRESENTE"
    print(f"  {padrao:<24} {n:>3}  {status}")

print()
print("  amostra de nomes gerados pelo estagio 2 novo:")
for g in gerados[:8]:
    print(f"    {g}")
