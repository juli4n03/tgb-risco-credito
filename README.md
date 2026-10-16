# Behaviour Scoring em Big Data — V2

Reconstrução do TCC **"Análise Comportamental de Clientes usando Big Data: Aplicação de Modelos de Regressão Logística"** (Juliano Cesar da Silva, Bacharelado em Estatística — UFSCar, orientação Dr. Márcio Luis Lanfredi Viola, setembro/2026) sobre **Databricks + Unity Catalog**, com o objetivo de superar as limitações técnicas que travaram a V1.

A monografia original (`TGB___Behaviour_em_Big_Data__Corrigido__v3.pdf`) serve como especificação metodológica deste
repositório. Ela fica fora do controle de versão (`.gitignore`). A V1 está em
[juli4n03/tcc-risco-credito](https://github.com/juli4n03/tcc-risco-credito).

## Estado atual (outubro/2026)

O pipeline foi refeito em quatro fases, como Jobs serverless e um pipeline declarativo definidos em bundle
(`databricks.yml` + [`resources/`](resources)). O código fica em [`Projeto_V2/pipeline/`](Projeto_V2/pipeline)
e a documentação de cada fase (relatório descritivo, grafo HTML e `.excalidraw`) em
[`Projeto_V2/documentacao/`](Projeto_V2/documentacao). **Comece pelo relatório final:**
[`fase_4/fase4_relatorio_final.html`](Projeto_V2/documentacao/fase_4/fase4_relatorio_final.html).

| Fase | Conteúdo | Job | Documentação |
|---|---|---|---|
| 1 | Bronze (17 fontes, 243 mi linhas no Unity Catalog), spine com partição DES/OOS/OOT, perfil de 503 variáveis | `tcc_v2_fase1` | [`fase_1`](Projeto_V2/documentacao/fase_1) |
| 2 | 1.217 features point-in-time em 15 conjuntos (pipeline declarativo Lakeflow), base de modelagem | `tcc_v2_fase2` | [`fase_2`](Projeto_V2/documentacao/fase_2) |
| 3 | Funil e binning em DES, scorecard WoE (25 variáveis, `@champion`), XGBoost monotônico (`@challenger`), XGBoost sem restrição, LightGBM monotônico, CatBoost e EBM no MLflow/UC, avaliação no holdout de 2020 | `tcc_v2_fase3` | [`fase_3`](Projeto_V2/documentacao/fase_3) |
| 4 | Execução ponta a ponta, dashboard AI/BI, relatório final | `tcc_v2_ponta_a_ponta` | [`fase_4`](Projeto_V2/documentacao/fase_4) |

**Resultado no holdout (OOT, safras de 2020):**

| Modelo | Alias | Gini | KS | Estabilidade (competição) |
|---|---|---|---|---|
| XGBoost sem restrição | `@sem_restricao` | 0,627 | 0,477 | 0,606 |
| LightGBM monotônico | `@candidato` | 0,617 | 0,468 | 0,597 |
| XGBoost monotônico | `@challenger` | 0,617 | 0,469 | 0,596 |
| Scorecard WoE (25 variáveis) | `@champion` | 0,603 | 0,457 | 0,585 |
| CatBoost | `@candidato` | 0,598 | 0,453 | 0,591 |
| EBM (aditivo, sem interações) | `@candidato` | 0,589 | 0,449 | 0,577 |

Os boostings monotônicos ganham cerca de 0,014 de Gini do scorecard (IC pareado por bootstrap exclui zero); a verificação
cruzada com o Yggdrasil (skill data-science) chega aos mesmos níveis. Reprodutível: duas execuções seguidas dão resultados
idênticos. Sem vazamento temporal e com um caso por linha, ao contrário da V1.

```bash
databricks bundle deploy -t dev -p DEFAULT
databricks bundle run tcc_v2_ponta_a_ponta -t dev -p DEFAULT   # Fase 1 -> 2 -> 3 a partir do parquet do Kaggle
```

Plano e diagnóstico: [`Projeto_V2/_avancos/README_2026-10-15_Plano_V2.md`](Projeto_V2/_avancos/README_2026-10-15_Plano_V2.md).
Decisão sobre variáveis sensíveis (sexo mantido por ora no scorecard; idade mantida):
[`Projeto_V2/_avancos/README_2026-10-16_Variaveis_Sensiveis.md`](Projeto_V2/_avancos/README_2026-10-16_Variaveis_Sensiveis.md).
As seções abaixo descrevem a primeira versão da V2 (etapas `01_` a `06_01_`), mantida como referência.

---

## 1. Problema

Construir um modelo de **Behaviour Scoring** — escore de risco de crédito baseado no comportamento *pós-concessão* do cliente — sobre o dataset **Home Credit** (competição *Credit Risk Model Stability*, Kaggle).

- **Variável resposta:** `target` binária (1 = mau pagador, 0 = bom pagador)
- **Volume bruto:** 243.465.196 linhas × 493 colunas, distribuídas em 15 tabelas
- **Concentração:** 79% do volume está em `train_credit_bureau_a_2` (188,3 mi de linhas)
- **Taxa de evento global:** 3,04% (46.473 maus em 1.526.659 contratos na base central)

O dataset é **anonimizado na fonte**: rótulos categóricos aparecem como hashes (`c8e1a1d0`) ou máscaras (`P14048_169`). Isso limita a interpretação semântica, mas não a estatística.

### Estrutura hierárquica das tabelas

| Nível | Tabelas | Chave / relação |
|---|---|---|
| **Base** | `train_base` — `case_id`, `client_id`, `date_decision`, `target` | Núcleo do dataset |
| **Nível 0** (estáticas) | `static_0`, `static_cb` | Join direto por `case_id` |
| **Nível 1** (1 agrupamento) | `credit_bureau_a_1`, `credit_bureau_b_1`, `applprev_1`, `person_1`, `debitcard_1`, `deposit_1`, `other_1`, `tax_registry_a/b/c` | Requer agregação antes do join |
| **Nível 2** (2 agrupamentos) | `credit_bureau_a_2`, `credit_bureau_b_2`, `applprev_2`, `person_2` | Requer duas agregações |

As colunas seguem a convenção de sufixo **NPL** do Home Credit, usada no código para roteamento automático de agregação (`mapear_colunas_agg`):

| Sufixo | Tipo inferido | Tratamento |
|---|---|---|
| `P`, `A`, `T` | Numérica | `min`, `max`, `avg`, `sum`, `count` |
| `D` | Data | amplitude, `diff` para data de referência |
| `M`, `L` | Categórica | moda, nº de categorias distintas, nº de letras |

---

## 2. Baseline: o que a V1 entregou

Resultados do TCC, que a V2 precisa **igualar antes de tentar superar**:

| Métrica | V1 | Referência de mercado |
|---|---|---|
| **AUC-ROC** (treino) | **0,624** | ≥ 0,70 = boa discriminação |
| **KS** (teste) | **17,83%** | ≥ 30% = modelo bom |
| Variáveis finais | 270 (após tratamento de multicolinearidade) | — |
| Maior IV individual | 0,0956 | < 0,10 = poder preditivo fraco |

**Diagnóstico honesto da V1:** a discriminação é fraca, e isso é consistente com a EDA — *nenhuma* variável tem IV acima de 0,1. O modelo precisa agregar muitos sinais de baixa intensidade, e a regressão logística linear não dá conta sozinha.

### Ganho de engenharia já validado na V1

A migração de armazenamento CSV → Parquet reduziu o tempo total de *data profile* de **331,95 min para 31,27 min (≈ 90% de redução)**. A V2 mantém essa decisão e vai além, adotando **Delta Lake** para as camadas intermediárias.

### Limitações declaradas da V1 (seção "Planos futuros", pp. 60–61)

1. **XGBoost inviável** — `xgboost4j-spark` não tem suporte oficial no Windows, ambiente de desenvolvimento da V1. A comparação linear vs. não-linear ficou de fora.
2. **Alinhamento de score não implementado** — a transformação das probabilidades brutas (0–1) para escala de negócio gaussiana (ex.: 300–1000) não foi concluída.
3. O próprio texto recomenda "**idealmente em um ambiente operacional baseado em Linux**".

---

## 3. Por que a V2 existe

O Databricks resolve diretamente as três limitações acima:

| Limitação da V1 | Como a V2 resolve |
|---|---|
| XGBoost incompatível com Windows | Clusters Databricks rodam Linux; `xgboost.spark` disponível nativamente no DBR ML |
| Spark local limitado a 8 GB de driver | Compute elástico e serverless |
| Sem versionamento nem lineage dos dados intermediários | Unity Catalog + Delta Lake (time travel, schema evolution) |
| Sem rastreio de experimentos | MLflow integrado |

---

## 4. Arquitetura de dados

Tudo vive no Unity Catalog, catálogo `workspace`, schema `00_dados`, volume `v2_projeto`:

```
/Volumes/workspace/00_dados/v2_projeto/parquet_files/
├── train/                     # camada bronze — Parquet bruto do Kaggle
│   ├── train_base.parquet
│   ├── train_static_0_*.parquet
│   └── ...
├── train_processed/           # camada silver — Delta, um agregado por tabela-fonte
│   ├── Static_agg/            #   já na granularidade de case_id
│   ├── Static_CB_agg/
│   ├── Credit_Bureau_A_1_agg/
│   ├── Credit_Bureau_A_2_agg/
│   ├── Credit_Bureau_B_1_agg/
│   ├── Credit_Bureau_B_2_agg/
│   ├── Applprev_1_0_agg/
│   ├── Applprev_2_agg/
│   ├── Person_1_agg/  Person_2_agg/
│   ├── Tax_Registry_A_agg/  _B_agg/  _C_agg/
│   └── debitcard_agg/  deposit_agg/  other_agg/
├── Tab_Joins/                 # camada gold — joins incrementais
│   ├── tab_join_1/            #   train_base ⟕ Applprev_agg
│   ├── ...                    #   um por tabela agregada
│   └── tab_join_12/           #   ABT completa
└── Data_Train_Final/          # base de modelagem
```

**Padrão de gravação:** Delta com `mode("overwrite")` + `option("overwriteSchema", "true")`.

Os joins são **incrementais e materializados** (`tab_join_1` → `tab_join_12`), cada etapa persistida em Delta. Isso quebra o plano de execução do Spark e evita recomputar 12 joins encadeados a cada ação — decisão deliberada, dado o volume.

---

## 5. Pipeline

Os notebooks vivem no workspace em `/Users/<seu-usuário>/Projeto_V2/` e são espelhados aqui em [`Projeto_V2/`](Projeto_V2/).

### `00_Lib/` — biblioteca compartilhada

`00_Lib_Agregacoes.py` concentra toda a lógica de agregação e perfilamento. `CONFIG_TABELAS` é a fonte única de verdade para prefixo, nível, âncora temporal, origem e destino das 16 tabelas.

Acompanham dois testes: `_teste_logica_local.py` (sem Spark) e `_smoke_test.py` (end-to-end no Databricks, sem gravar).

### `01_Projeto_V2_Granularidade/` — 16 notebooks

Um notebook por tabela-fonte, cada um com ~60 linhas: declara `CHAVE`, chama `processar_tabela` e roda asserts de validação. Toda a lógica vive em `00_Lib`.

Produz, por `case_id`: métricas de posição e dispersão das numéricas; moda, cardinalidade e comprimento de string das categóricas; extremos, amplitude e distância até `date_decision` das datas; contagem de registros — tudo no histórico completo e em **janelas de 1, 3 e 6 meses** quando a tabela tem uma âncora de evento.

Ver [`_avancos/README.md`](Projeto_V2/_avancos/README.md) para o detalhe da refatoração.

### `02_Projeto_V2_Left_Join/` — 1 notebook

Carrega `train_base` + os 16 agregados e executa 12 `LEFT JOIN` sucessivos por `case_id`, materializando cada passo. Saída: `Tab_Joins/tab_join_12`.

### `03_Projeto_V2_Engineer_Analyst/` — 1 notebook

Data profile completo sobre a ABT (`tab_join_12`). Contém as versões **otimizadas em lote** dos perfiladores (`perfil_colunas_numericas_otimizado`, `..._categoricas_otimizado`, `..._data_otimizado`, com `batch_size=25`) e `inferir_tipos_colunas` para classificação automática de schema.

Estatísticas calculadas por coluna numérica: contagem, média, desvio, variância, min/max, nulos e % de nulos, percentis (5, 10, 25, 50, 75, 90, 95), IQR, limites de Tukey, contagem de outliers inferiores/superiores — e as flags de elegibilidade.

### `04_Projeto_V2_Tabela_Final/` — 1 notebook

Aplica os critérios de **variável elegível** definidos no TCC (seção 3.5) e materializa `Data_Train_Final`.

> Uma variável é *eleita* se, e somente se:
> - **Variabilidade = 1** → coeficiente de variação (σ/x̄) > 0,1
> - **% de nulos = 0** → percentual de nulos ≤ 5%

### `06_01_Projeto_V2_Tabela_Reg_Logistica/` — 1 notebook ⚠️ **em andamento**

Estado atual: perfil por safra (`date_format(coluna, "yyyy-MM")`), pré-processamento e **Optimal Binning** via biblioteca `optbinning` (`solver="cp"`), com extração dos `splits` para aplicação distribuída através de `pyspark.ml.feature.Bucketizer`.

Padrão de execução: o `fit` do binning roda em **amostra de 10% coletada em Pandas** (`sample(False, 0.1, seed=42).toPandas()`), e os cortes resultantes são aplicados na base completa em Spark. Isso evita estourar a memória do driver.

**O notebook termina aqui.** Não há ainda regressão logística, pipeline de ML nem avaliação.

---

## 6. Metodologia estatística (herdada do TCC)

### Seleção de variáveis

- **Weight of Evidence (WoE):** `WoE_i = ln[ P(X_i | Y=0) / P(X_i | Y=1) ]`
- **Information Value (IV):** `IV = Σ [P(X_i|Y=0) − P(X_i|Y=1)] × WoE_i`

| IV | Interpretação |
|---|---|
| < 0,02 | Insuficiente |
| 0,02 – 0,10 | Fraco |
| 0,10 – 0,30 | Médio |
| 0,30 – 0,50 | Forte |
| ≥ 0,50 | Suspeita de overfitting |

### Multicolinearidade

- **Pearson (ρ)** entre numéricas
- **V de Cramér** entre categóricas: `V = √( χ² / (n·q) )`, com `q = min(linhas−1, colunas−1)`
- **Razão Eta (η) / R²** entre numérica e categórica

**Regra de desempate:** pares com V de Cramér > 0,5 formam clusters; dentro de cada cluster mantém-se a variável de **maior KS**, usando **IV como critério secundário**. As demais são descartadas.

### Desenho amostral

Janelas retrospectivas de **1, 3 e 6 meses**, com corte por safra:

| Safras | Destino |
|---|---|
| 2019-01 a 2019-05 | **Descartadas** — sem janela de 6 meses completa |
| 2019-06 a 2020-03 | **DES** (desenvolvimento) + **OOS** (out of sample) |
| 2020-05 em diante | **OOT** (out of time) |

### Modelo

Pipeline Spark ML: `StringIndexer` → `OneHotEncoder` → `VectorAssembler` → `LogisticRegression` com regularização **Lasso (L1)**, `elasticNetParam = 1.0`.

Otimização por `CrossValidator` (3 folds) sobre grid de `regParam` × `elasticNetParam`, com **AUC-ROC** como métrica de seleção.

---

## 7. Roadmap da V2

### Fechar a paridade com a V1

- [ ] Concluir `06_01` — aplicar `Bucketizer` na base completa, calcular WoE/IV pós-binning
- [ ] Implementar a análise de multicolinearidade (V de Cramér > 0,5 + desempate por KS/IV)
- [ ] Implementar o split DES / OOS / OOT por safra
- [ ] Treinar a regressão logística Lasso com `CrossValidator`
- [ ] Reproduzir as métricas da V1 (AUC 0,624 / KS 17,83%) como sanity check

### Superar a V1

- [ ] **XGBoost** (`06_02`) — destravado pelo ambiente Linux; mesmo pipeline e validação cruzada, comparação direta contra a logística. *Era o item 1 dos "planos futuros" do TCC.*
- [ ] **Alinhamento de score** — transformar `p ∈ (0,1)` em escala gaussiana de negócio (300–1000). *Item 2 dos "planos futuros".*
- [x] **Feature engineering temporal** — ✅ feito na etapa 01: `num_letras`, moda, `total_registros`, `diff` contra `date_decision` e janelas de 1/3/6 meses. Falta regravar `train_processed/`.
- [ ] **MLflow** — rastrear experimentos, parâmetros e métricas; registrar o modelo campeão no Unity Catalog
- [ ] **PSI (Population Stability Index)** — citado na introdução do TCC mas nunca implementado; essencial para monitorar drift entre DES e OOT

### Engenharia

- [ ] Executar a nova etapa 01 e regravar `train_processed/` (começar pelas tabelas pequenas)
- [ ] Versionar os notebooks em Git
- [ ] Orquestrar o pipeline como Lakeflow Job, substituindo a execução manual notebook a notebook
- [ ] Migrar as leituras/escritas de caminhos de Volume para **tabelas gerenciadas do Unity Catalog** — habilita lineage, controle de acesso e otimização automática
- [ ] Remover os blocos `SparkSession.builder.config(...)` das etapas 02–06 (ver seção 9; a etapa 01 já está limpa)

---

## 8. Estado atual do código

| Etapa | Notebooks | Status |
|---|---|---|
| 00 — Biblioteca | 1 + 2 testes | ✅ Refatorada e testada |
| 01 — Granularidade | 16 | ✅ Reescrita — falta regravar `train_processed/` |
| 02 — Left Join | 1 | ✅ Completo |
| 03 — Data Profile | 1 | ✅ Completo |
| 04 — Tabela Final | 1 | ✅ Completo |
| 05 — *(não existe)* | 0 | ⬜ Lacuna na numeração |
| 06_01 — Regressão Logística | 1 | 🚧 Parcial — para no Optimal Binning |
| 06_02 — XGBoost | 0 | ⬜ Não iniciado |

Os notebooks originais da etapa 01 estão preservados em `Projeto_V2/_backup_v2_original/`. As tabelas em `train_processed/` **ainda são as antigas** — a nova etapa 01 foi validada mas não executada em produção.

---

## 9. Dívida técnica conhecida

> As dívidas da **etapa 01** listadas aqui foram resolvidas na refatoração — ver [`_avancos/README.md`](Projeto_V2/_avancos/README.md). O que segue vale para as etapas 02, 03, 04 e 06, ainda não revisadas.

**Compute serverless não aceita `.cache()`/`.persist()`.** O Spark Connect rejeita com `NOT_SUPPORTED_WITH_SERVERLESS`. Descoberto ao testar a etapa 01.

**Colunas de data são `string` no Parquet bruto.** As tabelas em `train_processed/` têm `_latest`/`_less` gravadas como string. Funciona por cast implícito, mas quebra aritmética de data a jusante. A nova etapa 01 faz cast explícito; as demais etapas ainda não.

**Configuração de Spark herdada do ambiente local.** Os notebooks das etapas 02–06 abrem com um bloco assim:

```python
spark = SparkSession.builder \
    .appName("Data_Profile") \
    .config("spark.driver.memory", "8g") \
    .config("spark.driver.host", "localhost") \
    .config("spark.dynamicAllocation.enabled", "false") \
    .getOrCreate()
```

No Databricks a sessão `spark` **já existe** e essas configs são ignoradas ou nocivas — `driver.host=localhost` e `dynamicAllocation=false` são resquícios do Spark standalone no Windows da V1. Devem ser removidas.

**`!pip install optbinning` inline.** Funciona, mas reinstala a cada execução do notebook. Migrar para uma biblioteca de cluster ou `%pip install` no topo do notebook.

**Imports duplicados.** Vários notebooks reimportam `functions as F`, `DataFrame` e os tipos do PySpark em múltiplas células.

**Typos em nomes de arquivo** — preservados para não quebrar referências existentes:
- `00_Projeto_V2_Left_Joi` (falta o "n")
- `00_Projeto_V2_Engenieer_Analyst` ("Engenieer")

---

## 10. Setup local

```bash
# Ambiente Python (uv)
.\.venv\Scripts\activate

# Sincronizar notebooks local → workspace
export MSYS_NO_PATHCONV=1   # Git Bash apenas — ver nota abaixo
databricks sync ./Projeto_V2 /Users/<seu-usuário>/Projeto_V2 --watch

# Exportar workspace → local
databricks workspace export-dir /Users/<seu-usuário>/Projeto_V2 ./Projeto_V2
```

**Nota Git Bash (Windows):** o MSYS converte caminhos iniciados por `/` em caminhos Windows, e o CLI falha com `Path (C:/Program Files/Git/Users/...) doesn't start with '/'`. Exporte `MSYS_NO_PATHCONV=1` antes de qualquer comando com caminho de workspace.

**Nota App Control:** o `python.exe` dentro de `.venv/Scripts/` pode ser bloqueado por política corporativa (`os error 4551`). Nesse caso use o interpretador base do `uv` diretamente.

### Configuração

| Arquivo | Papel |
|---|---|
| `databricks.yml` | Bundle `Projetos`, target `dev` (default, `mode: development`) |
| `.databricks/.databricks.env` | Gerado pela extensão VS Code — serverless com `DATABRICKS_SERVERLESS_COMPUTE_ID=auto` |
| `.vscode/settings.json` | Marcadores de célula `# COMMAND ----------` para o Jupyter interativo |
| `teste.py` | Smoke test do Databricks Connect — cria um DataFrame trivial e valida a conexão |

O bundle ainda **não declara recursos** (jobs, pipelines). O diretório de deploy `.bundle/Projetos/dev/files` está vazio no workspace: nenhum `bundle deploy` foi executado até hoje.

---

## 11. Referências

Bibliografia completa nas pp. 63–64 do PDF. Principais:

- **BUSSAB & MORETTIN** (2017). *Estatística Básica*, 9ª ed. Saraiva.
- **CORDEIRO, G. M.** (2024). *Modelos Lineares Generalizados e Extensões*. Blucher.
- **MOREIRA, P. D.** (2014). *Comparação do desempenho de modelos de Credit Scoring utilizando diferentes composições amostrais*. UFRGS.
- **SELAU, L. P. R.** (2012). *Modelagem para concessão de crédito a pessoas físicas em empresas comerciais*.
- **NAVAS-PALENCIA, G.** (2022). *Optimal binning: mathematical programming formulation* — base teórica da lib `optbinning`.
- **Moody's Analytics** (2020). *Automating Interpretable Machine Learning Scorecards*.
- Dataset: [Home Credit — Credit Risk Model Stability (Kaggle)](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability)
