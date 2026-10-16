# Avanços — Refatoração da Etapa 01 (Granularidade)

Revisão completa dos 16 notebooks de agregação. Todos os achados foram **verificados contra os dados gravados no workspace**, não só lendo código.

---

## O que estava errado

| # | Problema | Evidência |
|---|---|---|
| 1 | `Static_0` e `Static_CB` usavam `train_tax_registry_c` na linha 293 — copy-paste. Executados de ponta a ponta, quebravam com `NameError`. | Delta log: `Static_agg` tem 168 colunas **cruas** (`actualdpdtolerance_344P`), sem prefixo de agregação |
| 2 | Os mesmos dois notebooks gravavam o DataFrame **bruto** (`train_static_0.write`), não o agregado | 1.526.659 linhas — idêntico à origem |
| 3 | 48 colunas de `Credit_Bureau_B_1_agg` nomeadas com prefixo `credit_bureau_a_` | Confirmado no schema gravado |
| 4 | Explosão combinatória no Nível 2: 19 colunas brutas → **385 colunas** | `Credit_Bureau_A_2_agg` |
| 5 | Combinações sem sentido estatístico: soma de desvios-padrão, desvio-padrão de medianas | 8 colunas de cada padrão, ≈56 no total |
| 6 | `variance` **e** `stddev` juntas — correlação 1 por construção | Ambas em todos os `_agg` |
| 7 | **Datas gravadas como `string`** | `deposit_openingdate_313D_latest` → `"type":"string"` |
| 8 | ~250 linhas de funções duplicadas × 16 notebooks | — |
| 9 | Config Spark do Windows local (`driver.host=localhost`, `dynamicAllocation=false`) | Herança da V1 |
| 10 | **Faltavam as features de maior IV da V1**: `num_letras`, moda, `total_registros`, janelas 1M/3M/6M, `diff` contra data de referência | Tabelas 5.5 e 5.11 do TCC |

O item 10 é o de maior impacto: na V1, `Max_num_letras_Motivo_Rejeicao_6M` tinha o maior IV (0,0956) e `Moda_Status_6M` o maior coeficiente do modelo (β = 4,98). Nada disso existia na V2.

**Nota honesta:** os prefixos trocados (item 3) foram testados e **não quebram** o join da etapa 02 — cruzei os 16 schemas e não há uma única colisão de nome. É dívida de rastreabilidade, não defeito funcional.

---

## O que foi feito

### `00_Lib/00_Lib_Agregacoes.py` — biblioteca compartilhada

Fonte única de verdade. `CONFIG_TABELAS` define prefixo, nível, âncora temporal, origem e destino de cada uma das 16 tabelas — o que **elimina por construção** a classe de bug em que um notebook rotula colunas com o prefixo de outro.

Principais funções:

| Função | Papel |
|---|---|
| `mapear_colunas_npl` | Classificação por sufixo NPL, unificando `mapear_colunas_robusto` + `mapear_colunas_agg` |
| `normalizar_datas` | Cast `string` → `date` nas colunas `D` |
| `construir_expressoes` | Agregações + janelas em **uma única passada** (via `F.when`, sem re-scan) |
| `construir_expressoes_estagio2` | Estágio 2 do Nível 2, podado por tipo de métrica |
| `agregar_nivel_1` / `agregar_nivel_2` / `processar_tabela` | Orquestração |
| `perfil_numericas` / `perfil_categoricas` / `perfil_datas` | Data profile otimizado |

### Features reintroduzidas

Para **categóricas**: `moda` (via `F.mode`), `max_num_letras`, `min_num_letras`, `num_categorias`.
Para **todas**: `total_registros` por `case_id`.
Para **datas**: `diff_recente` e `diff_antigo` contra `date_decision`.

### Janelas retrospectivas de 1, 3 e 6 meses

Ancoradas em `date_decision` da `train_base`, com a âncora de evento escolhida por tabela:

| Tabela | Âncora |
|---|---|
| `applprev_1` | `creationdate_885D` |
| `credit_bureau_a_1` | `dateofcredstart_181D` |
| `credit_bureau_b_1` | `contractdate_551D` |
| `credit_bureau_b_2` | `pmts_date_1107D` |
| `debitcard_1` / `deposit_1` | `openingdate_857D` / `openingdate_313D` |
| `tax_registry_a/b/c` | `recorddate_` / `deductiondate_` / `processingdate_` |
| `person_1`, `person_2`, `other_1`, `applprev_2`, `credit_bureau_a_2`, `static_*` | **sem âncora** → sem janelas |

Implementadas com `F.when(condicao, coluna)` dentro do `groupBy`, não com filtros separados: todas as janelas saem na mesma passada.

### Os 16 notebooks

Reduzidos de ~400 para ~60 linhas. Cada um declara `CHAVE = "..."`, chama `processar_tabela` e roda asserts de validação (uma linha por `case_id`, sem colunas duplicadas). São executáveis de ponta a ponta, sem dependência de ordem manual de células.

---

## Validação

**Teste de lógica local** (`00_Lib/_teste_logica_local.py`) — roda sem Spark:

- Classificação NPL comparada ao regex antigo em **221 colunas reais**: resultado idêntico (53/99/15 e 6/37/9). O regex novo é mais estrito e não perde nada.
- Estágio 2: 384 → 178 colunas (**−53,6%**), com todas as combinações sem sentido zeradas.

**Smoke test no Databricks** (`00_Lib/_smoke_test.py`) — serverless, `SUCCESS`, sem gravar nada. Asserts que passaram:

- granularidade de uma linha por `case_id`
- prefixo correto em 100% das colunas
- encaixe temporal `1M ≤ 3M ≤ 6M ≤ histórico`
- colunas `_latest`/`_less` com tipo `date`
- nenhuma janela gerada quando não há âncora
- estágio 2 sem combinações sem sentido

**Resultado medido em 5 tabelas:**

| Tabela | Origem | Antes | Depois | Janelas | Moda | num_letras | diff |
|---|---|---|---|---|---|---|---|
| `deposit_1` | 5 | 15 | 31 | 12 | 0 | 0 | 4 |
| `debitcard_1` | 6 | 28 | 58 | 30 | 0 | 0 | 2 |
| `tax_registry_c` | 5 | 12 | 43 | 24 | 4 | 8 | 2 |
| `other_1` | 7 | 41 | **37** | 0 | 0 | 0 | 0 |
| `person_2` (Nível 2) | 11 | 47 | 51 | 0 | 6 | 24 | 0 |

`other_1` **encolheu** — não tem âncora nem categóricas, então só sentiu a remoção de `variance`. `person_2` cresceu pouco apesar de ganhar 30 features novas, porque a poda do estágio 2 compensou.

### Dois problemas descobertos durante os testes

1. **`.cache()` não funciona em serverless.** Eu tinha adicionado como otimização; o Spark Connect rejeita com `NOT_SUPPORTED_WITH_SERVERLESS`. Removido — a otimização do `count()` único permanece.
2. **As datas eram string.** Só apareceu ao rodar de verdade: `perfil_datas` estourou `TypeError` ao subtrair duas strings. A versão antiga funcionava por acidente (cast implícito do `datediff` + ordem lexicográfica de datas ISO).

---

## Estado atual

```
Projeto_V2/
├── 00_Lib/
│   ├── 00_Lib_Agregacoes.py         biblioteca compartilhada
│   ├── _smoke_test.py               teste end-to-end no Databricks
│   ├── _teste_logica_local.py       teste sem Spark
│   └── _schemas_referencia/         schemas reais para o teste local
├── 01_Projeto_V2_Granularidade/     16 notebooks reescritos
├── _backup_v2_original/             os 16 originais, intactos
└── _avancos/                        este documento
```

**Nada foi sobrescrito em produção.** A versão nova está em `/Users/<usuário>/Projeto_V2_teste/` no workspace; `/Users/<usuário>/Projeto_V2/` continua com os notebooks originais e as tabelas `train_processed/` seguem sendo as antigas.

---

## Passos futuros

### Imediato — promover a etapa 01

1. Rodar os 16 notebooks novos e regravar `train_processed/`. Começar pelas pequenas (`deposit`, `debitcard`, `tax_registry_*`) e deixar `credit_bureau_a_2` (188 mi de linhas) por último.
2. **Atenção ao contrato:** as colunas de `Static_agg` e `Static_CB_agg` agora recebem os prefixos `static_` e `static_cb_`. As etapas 02–04 fazem join por `case_id` e usam listas dinâmicas de colunas, então devem absorver a mudança — mas vale conferir antes.
3. Promover de `Projeto_V2_teste/` para `Projeto_V2/` no workspace.

### Etapas seguintes

4. **Etapa 02** — os 12 joins encadeados podem virar um `reduce`, dirigido pelo mesmo `CONFIG_TABELAS`.
5. **Etapa 03** — aproveitar `calcula_crammer_iv` de `00_Scripts_V1/Script renato/rotinas_engenharia_.py`: V de Cramér distribuído em Spark puro, sem `toPandas`. Evitar `calcula_pearson_v2` do mesmo arquivo (O(n²) em jobs Spark).
6. **Etapa 06_01** — está incompleta, para no Optimal Binning. Falta a regressão logística, o split DES/OOS/OOT por safra e a avaliação. O binning hoje roda em amostra de 10% coletada no driver; `categoriza_variaveis_numericas` (DecisionTree do Spark ML, mesmo arquivo do Renato) é uma alternativa distribuída.
7. **`06_02` — XGBoost.** Era o item 1 dos "planos futuros" do TCC, bloqueado por `xgboost4j-spark` não suportar Windows. O Databricks roda Linux; está destravado.
8. **Alinhamento de score** para escala 300–1000. Item 2 dos planos futuros.
9. **PSI** entre DES e OOT — citado na introdução do TCC, nunca implementado.
10. **MLflow** para rastrear experimentos e registrar o modelo campeão no Unity Catalog.
11. **Orquestração** como Lakeflow Job, substituindo a execução manual notebook a notebook.

### Referência de sucesso

A V1 chegou a **AUC 0,624 / KS 17,83%** com 270 variáveis. Reproduzir esse número é o sanity check antes de tentar superá-lo.
