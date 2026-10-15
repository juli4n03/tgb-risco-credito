# TCC – Risco de Crédito: recomendações e melhorias

> **Escopo.** Recomendações de **engenharia** (performance, arquitetura, qualidade, reprodutibilidade) e de **data science** (metodologia estatística, validação, vazamento, seleção, modelagem, monitoramento) para o projeto `tcc-risco-credito` (base Home Credit – Credit Risk Model Stability), já pensando na migração do processamento para o **Databricks**.
>
> **Como ler.**
> - Os IDs `ENG-xx` e `DS-xx` são os mesmos do mapa mestre do projeto (catálogo de 72 problemas verificados: 35 de engenharia e 37 de data science).
> - Evidências no formato `caminho/arquivo.py:linha` ou `arquivo.ipynb célula N`, relativas à raiz do repositório (os scripts estão em `pipeline/…`).
> - Constantes em MAIÚSCULAS (RAW_TRAIN, BASE_FINAL, BASE_CATEGORIZADA…) vêm de `src/tgb/config.py`.
> - Números no formato brasileiro (1.526.659; 3,14%). Todos vêm do código, das saídas salvas nos notebooks ou dos arquivos de `reports/` e `docs/`. Nada foi executado para produzir este documento. Quando um número não existe no repositório, o texto diz "não encontrado" ou "a medir".
> - **Severidade**: crítica (invalida um resultado central ou impede a reprodução), alta, média, baixa.
> - **Esforço**: **P** = até 1 dia; **M** = 2 a 5 dias; **G** = mais de 1 semana (estimativas para uma pessoa, já no Databricks).
> - Nomes de catálogo, schemas e tabelas do Unity Catalog (`tcc_credito.bronze.…`) são **sugestões**. Ajuste-os ao workspace disponível.

---

## Sumário

1. [Sumário executivo](#1-sumário-executivo)
2. [Tabela-resumo priorizada](#2-tabela-resumo-priorizada)
3. [Engenharia](#3-engenharia)
4. [Data science](#4-data-science)
5. [Arquitetura-alvo no Databricks](#5-arquitetura-alvo-no-databricks)
6. [Roteiro em fases, com checklist](#6-roteiro-em-fases-com-checklist)
7. [Itens em aberto e dúvidas a confirmar](#7-itens-em-aberto-e-dúvidas-a-confirmar)

---

## 1. Sumário executivo

### 1.1 Situação atual em uma frase

O projeto tem uma boa ideia de fundo: scorecard com binning ótimo e regressão logística, XGBoost como desafiante e foco em estabilidade por safra. Mas o resultado atual (**AUC de treino 0,624, KS de teste 0,1783**, 260 variáveis-base e 687 dummies) **não pode ser defendido como medida de desempenho**, porque a base de modelagem tem o grão errado, há vazamento temporal, não existe validação fora do tempo e o pipeline não roda de ponta a ponta a partir dos dados brutos.

### 1.2 O que está bom e deve ser mantido

| Ponto forte | Onde | Por que manter |
|---|---|---|
| Caminhos centralizados em um módulo (`src/tgb/config.py`) e download automatizado (`scripts/download_data.py`) | `src/tgb/config.py:16-75`; `scripts/download_data.py:24-55` | É a semente da configuração por ambiente. No Databricks, as constantes viram nomes de tabelas do Unity Catalog. |
| Escolha de PySpark para tabelas de até 188.298.452 linhas (credit_bureau_a_2) | etapas 01–09 | Transfere direto para o Databricks; o problema não é a ferramenta, é o padrão de uso (ver seção 3.3). |
| Abordagem de scorecard: binning ótimo (optbinning), IV, WoE, regressão logística | `pipeline/05_tratamento_categorizacao/20250517_Tratamento_Categorizacao.py:203-291` | É a abordagem certa para um TCC de Estatística (interpretável, auditável). Falta corrigir os parâmetros e o momento do ajuste (DS-03, DS-07, DS-35). |
| Plano amostral pensado com DES/OOS **e OOT a partir de 2020-04** | `docs/20241008_Projeto_TGA.xlsx`, aba "05 - Plano Amostral" | O desenho estava certo no papel; só não foi implementado (DS-04, DS-05). |
| Marcação DES/OOS estratificada por safra, com seed | `pipeline/02_amostra_estratificada/20250319_Amostra_Estratificada.ipynb` célula 6 | Ideia correta; precisa ser determinística (hash) e chegar até o modelo (ENG-30, DS-05). |
| Atenção à estabilidade (critério da competição: Gini por WEEK_NUM) e uso de relatório de mercado como modelo de documentação (abas out.METRICAS, out.ESTABILIDADE, out.WOE.Safra) | `docs/20241112_Report_terceiro_Modelo_ALTA_UTLZ_V6.xlsx` | O formato das tabelas é um bom alvo para o TCC. O arquivo em si é um problema de confidencialidade (ENG-31). |
| Perfis exploratórios por tabela e inventário das fontes | `reports/01_engenharia_dados/perfis/bases_iniciais/*.xlsx`; `docs/20241008_Projeto_TGA.xlsx` | Úteis como registro da EDA, depois de corrigir os percentis (DS-19) e o perfil contaminado de static (ENG-14). |
| Dicionário oficial versionado (`docs/feature_definitions.csv`, 465 variáveis) e dicionário LaTeX do modelo | `docs/`; `reports/09_modelagem/20250621_Variaveis.txt` | Base para comentários de coluna no Unity Catalog e para o apêndice do TCC (DS-36). |
| Janelas de 1, 3 e 6 meses como conceito de recência | etapa 03 | O conceito é bom; a âncora (fim do mês) é que precisa mudar para a `date_decision` (DS-02, DS-32). |

### 1.3 Os 10 problemas mais graves

| # | ID | Problema | Consequência |
|---|---|---|---|
| 1 | **DS-01** | A base de modelagem tem **3.282.419 linhas e 110.573 eventos**, contra **1.526.659 casos e 47.994 maus** na `train_base`. O `randomSplit` é por linha. | O mesmo cliente aparece no treino e no teste. AUC/KS ficam otimistas e IV, binning e testes ficam ponderados por duplicatas. |
| 2 | **DS-02** | Features ancoradas no **fim do mês** (FOTO), não na `date_decision`. Caso documentado com registro **14 dias depois** da decisão (case 2651214). | Vazamento temporal: o escore usa informação que não existia no momento da concessão. |
| 3 | **DS-04 / DS-05** | Sem OOT e sem análise de estabilidade; a marcação DES/OOS da etapa 02 é descartada na etapa 08 e a etapa 09 refaz um `randomSplit([0.7, 0.3], seed=123)`. | Não se mede o que a competição avalia (estabilidade do Gini por semana); métricas misturam safras pré e pós-COVID (taxa de maus de 1,96% a 4,68%). |
| 4 | **DS-03** | Corte de nulos, binning, IV, Cramér, Pearson e regressões calculados na **base inteira**, antes do split. | A OOS deixa de ser independente; erro metodológico visível para a banca. |
| 5 | **DS-07** | `monotonic_trend='ascending'` imposto às 234 numéricas: **167** ficam com um único bin `(-inf, inf)` + Missing. | Relações decrescentes (idade, valores, recência) viram indicador de missing; o IV passa a medir presença da fonte. |
| 6 | **DS-06** | **577.562 casos (37,83%)** de safras fora das fotos (201906–202003) entram sem nenhuma feature. | O bin "Missing" codifica a safra, não o cliente. |
| 7 | **DS-09 / DS-08** | A seleção da etapa 07 não é aplicada (nenhum código lê `20250531_Variaveis_Selecionadas.txt`) e o Pearson usa `n = dataframe.count()` (r encolhido). | O texto do TCC descreveria uma seleção que não aconteceu; o modelo carrega constantes e cópias (2.022 pares com V ≥ 0,9). |
| 8 | **ENG-01 / ENG-02** | BASE_MODELAGEM_TRATADA, `applrev_numericas/categoricas`, BASE_TRATADA e DADOS_COM_SCORE não têm produtor ativo; BASE_CATEGORIZADA é lida e sobrescrita pelo mesmo script. | O pipeline só "roda" com checkpoints copiados da pasta antiga (`scripts/organizar_dados.py`). Os números do TCC não são reproduzíveis. |
| 9 | **ENG-03** | Bug de checkpoint: o join 4 grava `base_join3` em `base_join_4` (`pipeline/04_base_final/20250402_Base_Final.py:346-352`). | As features de person somem em silêncio. Junto com bureau_a1 (não lido) e o corte de nulos, o modelo fica sem as fontes de bureau (DS-18). |
| 10 | **ENG-15 / 17 / 19 / 20** | Releitura dos brutos a cada foto × janela, pivot/unpivot, `toPandas`/`collect`, loops pareados (~184 mil jobs no Cramér, ~119 mil no Pearson), 7 joins com checkpoint. | Horas a dias de processamento local para resultados que depois são descartados (~82% das linhas e ~91% das colunas). |

Item fora do ranking técnico, mas **urgente**: **ENG-31**, relatório corporativo de terceiro (`docs/20241112_Report_terceiro_Modelo_ALTA_UTLZ_V6.xlsx`, 20,7 MB) versionado e publicado em `origin/main`. Confirmar a autorização e, se não houver, remover do histórico.

### 1.4 Ganho esperado

**Engenharia (verificável pela contagem de operações, não por tempo, que precisa ser remedido no Databricks):**

- Features: de 4 materializações dos mesmos dados (TEMP_DIR → FEATURES_JANELA → FEATURES_FOTO → FEATURES_COMPLETAS) e 30 releituras dos brutos por tabela para **uma agregação por fonte**, gravada uma vez como tabela Delta com **uma linha por case_id**.
- Base final: de 7 joins encadeados com escrita, glob, mergeSchema e count para **um único plano de joins** sobre tabelas já enxutas.
- Seleção: de ~184 mil jobs (Cramér) + ~119 mil (Pearson) + ~1.000 (regressões) para **poucas agregações em lote**.
- Binning: de 468 `collect` (x e y separados para 234 variáveis, ~1,54 bilhão de valores no driver) para **uma agregação de contagens** ou um `toPandas` único e colunar da amostra DES.
- Reprodutibilidade: pipeline executável de ponta a ponta como **Lakeflow Job** versionado em bundle, com tabelas Delta (time travel) e runs no MLflow.

**Data science:**

- Métricas **honestas**: um cliente por linha, features no momento da decisão, binning e seleção ajustados só em DES, avaliação em OOS e em OOT, Gini por WEEK_NUM e métrica de estabilidade da competição.
- Não dá para prever se o desempenho vai **subir ou cair**. A remoção do vazamento e das duplicatas tende a reduzir as métricas; a entrada das fontes de bureau (hoje perdidas, DS-18) e o binning sem a tendência imposta (DS-07) tendem a aumentá-las. O ganho garantido é de **validade**: o número que for para o TCC poderá ser defendido.
- Modelo interpretável (scorecard WoE com um coeficiente por variável), calibrado por safra e documentado com tabelas geradas por código.

---

## 2. Tabela-resumo priorizada

**Prioridades**: **P0** = bloqueia a validade ou a reprodução do TCC (fazer primeiro); **P1** = necessário para um resultado defensável e um pipeline eficiente; **P2** = qualidade e robustez; **P3** = limpeza.

Vários itens são resolvidos pela mesma mudança estrutural (por exemplo, ENG-15, ENG-16, DS-02, DS-13, DS-14, DS-15, DS-16 e DS-32 caem juntos quando as features passam a ser calculadas point-in-time sobre a spine). A coluna "Resolvido por" indica isso.

| Prior. | ID | Título | Área | Sev. | Esf. | Impacto da correção | Onde | Resolvido por |
|---|---|---|---|---|---|---|---|---|
| P0 | DS-01 | Grão errado: mais linhas que casos; mesmo cliente em treino e teste | DS | crítica | M | Métricas independentes; IV e binning sem duplicatas | 03, 04, 05, 07, 08, 09 | Spine + features point-in-time |
| P0 | DS-02 | Vazamento temporal: features ancoradas no fim do mês | DS | crítica | G | Escore reproduzível na data da decisão | 03, 04 | Features point-in-time |
| P0 | DS-04 | Sem validação out-of-time nem estabilidade | DS | crítica | M | Mede o critério da competição | 02, 08, 09 | Tabela de partições + avaliação |
| P0 | DS-07 | `monotonic_trend='ascending'` colapsa 167/234 variáveis | DS | crítica | P | Recupera sinal de idade, valores, recência | 05 | — |
| P0 | DS-09 | Seleção não aplicada e sem critérios | DS | crítica | M | Modelo parcimonioso e coerente com o texto | 07, 08, 09 | Funil de seleção codificado |
| P0 | ENG-01 | Linhagem quebrada: artefatos sem produtor | ENG | crítica | G | Pipeline reexecutável do zero | 03, 05, 08, 09 | Job com tasks e tabelas UC |
| P0 | ENG-02 | BASE_CATEGORIZADA lida e sobrescrita; log em append | ENG | crítica | P | Fim do ciclo de dependência | 05 | Fit/transform separados |
| P0 | ENG-31 | Relatório do terceiro versionado e publicado | ENG | alta | P | Conformidade | docs | — |
| P0 | DS-03 | Binning, IV e seleção na base inteira | DS | alta | M | OOS/OOT independentes | 05, 07, 09 | Partição antes de qualquer etapa supervisionada |
| P0 | DS-05 | DES/OOS descartado; randomSplit por linha | DS | alta | P | Desenho amostral preservado | 02, 08, 09 | Tabela de partições |
| P0 | DS-06 | 37,8% dos casos sem features; Missing codifica a safra | DS | alta | M | Missing volta a significar "sem histórico" | 03, 04, 05 | Features point-in-time para todas as safras |
| P0 | ENG-03 | Bugs de checkpoint na etapa 04 (person perdida) | ENG | alta | P | Todas as fontes chegam à base | 04 | Join único |
| P1 | ENG-15 | Foto × janela com pivot/unpivot e releitura dos brutos | ENG | alta | G | Uma passagem por fonte | 03, 04 | Features point-in-time |
| P1 | ENG-16 | Lotes por LIMIT/OFFSET + union (applvet_VF) | ENG | crítica* | P | Elimina o padrão | 03 | ENG-15 |
| P1 | ENG-17 | Coleta no driver (toPandas/collect/UDF/Window global) | ENG | alta | M | Escala e evita OOM | 01, 03, 05, 09 | — |
| P1 | ENG-19 | Loops pareados com dezenas de milhares de jobs | ENG | alta | M | Seleção em minutos | 05, 07 | Agregações em lote |
| P1 | ENG-20 | Base larga, joins sequenciais, broadcast desligado | ENG | alta | M | Menos shuffle e I/O | 03, 04 | Join único + filtro de colunas |
| P1 | ENG-04 | Estado oculto do kernel, saídas incoerentes, pastas trocadas | ENG | alta | M | Código = resultado | 01, 03, 04 | Módulos + Job |
| P1 | ENG-06 | union posicional e mergeSchema | ENG | alta | P | Esquema garantido | 03, 04, 05, 07, 08, 09 | Delta com schema enforcement |
| P1 | ENG-07 | Sem testes, expectations ou CI | ENG | alta | M | Defeitos detectados antes de chegar ao modelo | todas | — |
| P1 | ENG-08 | Código duplicado, sem módulos | ENG | alta | G | Correção propaga para todos | todas | Pacote `tgb` |
| P1 | ENG-09 | Dependências sem versão | ENG | alta | P | Resultados estáveis entre execuções | 00 | — |
| P1 | ENG-13 | Glob de tax_registry mistura a/b/c | ENG | alta | P | Fontes b e c aproveitadas | 01, 03 | Bronze por fonte |
| P1 | ENG-25 | Relatórios manuais ou não reproduzíveis | ENG | alta | M | Tabelas do TCC geradas por código | 01, 07, 08, 09 | Task de relatórios |
| P1 | ENG-26 | Modelo não persistido; exportação de score quebrada | ENG | alta | P | Modelo recuperável e aplicável | 09 | MLflow + UC |
| P1 | DS-08 | Pearson enviesado | DS | crítica† | P | Redundância medida corretamente | 07 | — |
| P1 | DS-10 | Armadilha das dummies (keep + dropLast) | DS | alta | P | Coeficientes identificáveis | 09 | Logística sobre WoE |
| P1 | DS-11 | Multicolinearidade e redundância massivas | DS | alta | M | Coeficientes estáveis | 03, 05, 07, 09 | Features enxutas + funil |
| P1 | DS-12 | Features num_letras | DS | alta | P | Variáveis interpretáveis | 03, 05, 07 | — |
| P1 | DS-13 | Features de data com âncora e sinal inconsistentes | DS | alta | P | Recência com significado | 03 | Features point-in-time |
| P1 | DS-14 | População definida pela própria coluna de data | DS | alta | M | Cobertura real das fontes | 03 | Features point-in-time |
| P1 | DS-15 | INNER JOINs encadeados eliminam casos | DS | alta | P | Nenhum caso perdido | 03 | `groupBy` único + LEFT da spine |
| P1 | DS-16 | Pivot com `first()` descarta registros | DS | alta | M | Agregações completas | 03 | Agregação na tabela longa |
| P1 | DS-18 | Fontes perdidas (bureau, person, deposit, a_2…) | DS | alta | G | Inclui as fontes mais preditivas | 01, 03, 04, 05 | — |
| P1 | DS-22 | Categóricas sem tratamento; coeficientes extremos | DS | alta | M | Sem quase separação | 05, 07, 09 | Binning categórico |
| P1 | DS-23 | Importância por regressão linear subamostrada | DS | alta | P | Ranking comparável | 07 | IV/AUC univariados em DES |
| P1 | DS-26 | Métricas insuficientes; desempenho baixo | DS | média | M | Diagnóstico completo | 09 | Função de avaliação |
| P1 | DS-28 | XGBoost treinado na base inteira; índices ordinais | DS | alta | M | Desafiante válido | 09 | — |
| P1 | DS-30 | Modelo da planilha difere e usa índice como número | DS | alta | P | Um modelo oficial | docs, 09 | MLflow |
| P2 | ENG-05 | Drop na variável errada (notebook 04) | ENG | média | P | — | 04 | Join único |
| P2 | ENG-10 | SparkSession local, glob e caminhos absolutos | ENG | média | P | Código roda no Databricks | todas | — |
| P2 | ENG-11 | Perfil coluna a coluna sem cache | ENG | alta | M | EDA em poucas agregações | 01 | — |
| P2 | ENG-12 | CSV com inferSchema, pandas, leitura arquivo a arquivo | ENG | média | P | Ingestão única | 01 | Bronze |
| P2 | ENG-14 | Perfil de static contaminado por static_cb | ENG | média | P | EDA correta | 01 | Bronze por fonte |
| P2 | ENG-18 | Ações sem cache, ORDER BY global, withColumn em loop | ENG | média | P | Planos menores | todas | — |
| P2 | ENG-21 | Regras de binning em texto relidas por regex | ENG | média | P | Aplicação = ajuste | 05, 07 | Splits em JSON/MLflow |
| P2 | ENG-22 | Tipagem por igualdade de DataType; listas fixas | ENG | média | P | Nenhuma variável some | 05, 07, 08, 09 | Contrato de features |
| P2 | ENG-23 | Nomes com "." e chaves com tipos diferentes | ENG | média | P | Joins confiáveis | 03, 04, 05 | DDL Delta |
| P2 | ENG-24 | Escrita sem transação; particionamento ruim | ENG | média | P | ACID e histórico | 01, 03, 04, 08 | Delta |
| P2 | ENG-27 | Bugs em funções de perfil e de features | ENG | média | M | Resultados corretos | 01, 03 | Pacote com testes |
| P2 | ENG-28 | Bugs nos scripts de modelagem e alinhamento | ENG | média | P | Exclusões e gráficos corretos | 09 | — |
| P2 | ENG-29 | Fotos, janelas e rótulos fixos e inconsistentes | ENG | média | P | Parâmetros únicos | 03 | Config do Job |
| P2 | ENG-30 | Não determinismo (rand por partição; `set()`) | ENG | média | P | Mesma partição e mesmos coeficientes | 02, 05, 08, 09 | Split por hash |
| P2 | ENG-32 | Binários sem LFS; notebooks com saídas e caminhos pessoais | ENG | média | P | Repositório leve e sem dados pessoais | repositório | — |
| P2 | ENG-33 | Erros de unidade e soma na planilha de inventário | ENG | média | P | Benchmark correto no texto | 01/docs | — |
| P2 | DS-17 | Features não determinísticas (first, modo) | DS | média | P | Reprodutibilidade | 03 | `max_by` |
| P2 | DS-19 | `percentile_approx` com accuracy 8 | DS | média | P | Perfis válidos | 01 | — |
| P2 | DS-20 | Critério "Variável Eleita" frágil | DS | média | P | EDA coerente | 01 | — |
| P2 | DS-21 | IV/WoE da etapa 01 mal implementado | DS | alta‡ | P | — | 01 | Funções de `binning.py` |
| P2 | DS-24 | V de Cramér sem correção de viés; nulos inconsistentes | DS | média | P | Associação comparável | 05, 07 | — |
| P2 | DS-25 | Redundância na escala bruta | DS | média | P | Coerência com o modelo | 07 | Correlação entre WoE |
| P2 | DS-27 | Alinhamento de score sem derivação estatística | DS | média | M | Faixas validadas | 09 | — |
| P2 | DS-29 | Tuning não realizado | DS | média | P | Regularização justificada | 09 | — |
| P2 | DS-31 | Sentinelas e regra IQR indiscriminada | DS | média | P | Médias e recências limpas | 01, 03 | — |
| P2 | DS-32 | Janelas desalinhadas dos meses | DS | média | P | Janelas do tamanho do rótulo | 03 | Features point-in-time |
| P2 | DS-34 | person_1 mistura pessoas; persontype numérico | DS | média | P | Features do requerente | 03 | — |
| P2 | DS-35 | WoE não materializado; parâmetros implícitos | DS | média | P | WoE no modelo | 05 | — |
| P2 | DS-36 | Renomeações e traduções erradas | DS | média | P | Dicionário confiável | 01, docs | Comentários de coluna no UC |
| P3 | ENG-34 | README inconsistente; etapa 01 desacoplada | ENG | baixa | P | Documentação correta | 00, 01 | Reescrever a partir do Job |
| P3 | ENG-35 | Código morto e exploratórios misturados | ENG | baixa | P | Clareza | todas | — |
| P3 | DS-33 | target e chaves nas tabelas de features; sem flag de presença | DS | baixa | P | Evita vazamento acidental | 03 | Feature tables só com chaves |
| P3 | DS-37 | Filtros dos scripts de referência descartam variáveis | DS | baixa | P | — | referência | Não reaproveitar |

\* ENG-16: crítica para o script `20250309_Features_applvet_VF.ipynb`, que não alimentou o modelo.
† DS-08: crítica no método; o efeito prático foi limitado porque a seleção não foi aplicada (DS-09).
‡ DS-21: alta, mas fora do pipeline principal.

---

## 3. Engenharia

Cada item traz: **Problema**, **Evidência**, **Por que importa**, **Como corrigir** e **No Databricks**. Os trechos de código são exemplos corretos e autocontidos. Nomes de colunas e tabelas reais da base, nomes de tabelas UC sugeridos.

### 3.1 Reprodutibilidade e linhagem

#### ENG-01 — Linhagem quebrada: artefatos consumidos sem produtor (crítica · G)

- **Problema.** Cinco artefatos de que o modelo depende não são gerados por nenhum código ativo do repositório.
- **Evidência.**
  - BASE_MODELAGEM_TRATADA (`src/tgb/config.py:62`) é lida em `pipeline/09_modelagem/01_logistico/20250608_Modelo_Logistico.py:299` e `02_xgboost/20250608_Modelo_XGBoost.py:340`; só `scripts/organizar_dados.py:35` a copia da pasta antiga. A BASE_MODELAGEM gerada (`pipeline/08_base_modelagem/20250531_Criando_Base.py:433-450`) não tem target. O join que recupera o target (`20250531_Verificando_Safra.py:208-212`) não é gravado (l.330-332 comentadas).
  - `FEATURES_COMPLETAS/applrev/applrev_numericas` e `applrev_categoricas` (lidas em `pipeline/03_features/03_consolidacao/20250401_Juntando_applprev.py:33, 42`) não têm produtor.
  - A cópia TEMP_DIR → FEATURES_JANELA é manual; `organizar_dados.py:22-37` não migra FEATURES_JANELA, FEATURES_FOTO nem TEMP_DIR.
  - BASE_TRATADA: escrita comentada (`20250517_Tratamento_Categorizacao.py:740-754`); a função só existe em `pipeline/_arquivo/20250517_Base_Tratada_versao_anterior.py:134-166`.
  - DADOS_COM_SCORE: escrita comentada e dependente de `cv_model`, que não existe (`Modelo_Logistico.py:622-656`).
- **Por que importa.** Sem produtor, não se sabe quantas linhas, quais colunas e quais filtros têm as bases de entrada do modelo. É impossível defender, na banca, como os resultados foram obtidos.
- **Como corrigir.**
  1. Congelar o código atual em `pipeline/_legado/` (sem apagar; o git guarda o histórico).
  2. Reescrever o fluxo como **uma task por etapa**, cada uma lendo e gravando **tabelas nomeadas** (nunca pastas temporárias copiadas à mão).
  3. Regerar tudo numa execução completa a partir de RAW_TRAIN. Nenhum checkpoint copiado entra no fluxo novo; os legados ficam num schema `legado` só para diagnóstico (seção 6, fase 0).
- **No Databricks.** Lakeflow Job declarado em bundle (seção 5.4) com dependências entre tasks; tabelas Delta no Unity Catalog (`tcc_credito.silver.features_applprev`, `tcc_credito.gold.base_modelagem`…). A linhagem fica registrada automaticamente em `system.access.table_lineage` e visível no Catalog Explorer.

#### ENG-02 — BASE_CATEGORIZADA lida e sobrescrita pelo mesmo script; log em append (crítica · P)

- **Problema.** O script da etapa 05 ajusta o binning **na sua própria saída** e grava por cima dela. O log que vira regra é aberto em append.
- **Evidência.** `20250517_Tratamento_Categorizacao.py:1037-1041` lê BASE_CATEGORIZADA (`df_trat2`) para ajustar o binning; l.1074-1076 sobrescreve BASE_CATEGORIZADA com `df_final_binnado` (derivado de BASE_TRATADA, l.766). O arquivo `binning_result.txt` é aberto com `open(..., 'a')` (l.214) e depois reparseado (l.1055-1067).
- **Por que importa.** Num ambiente limpo o `glob` devolve lista vazia e `spark.read.parquet()` falha. Reexecuções duplicam os 234 blocos do log, e o parse pode aplicar regras antigas.
- **Como corrigir.** Separar **fit** (sobre a base tratada filtrada em DES) e **transform** (sobre todas as partições) em duas tasks; persistir as regras como dados estruturados (ver ENG-21); nunca ler e sobrescrever o mesmo caminho.

  ```python
  # Antes (resumo de 20250517_Tratamento_Categorizacao.py:1037-1076)
  df_trat2 = spark.read.option("mergeSchema", "true").parquet(*arquivos)   # glob de BASE_CATEGORIZADA
  optimal_binning_multicol_to_file(dataframe=df_trat2, logger=None, columns_to_bin=numericas,
                                   target_column="target", output_filepath=output_filepath)  # append
  binning_rules_for_application = parse_binning_log_for_application(log_content)            # regex
  df_final_binnado = apply_binning_rules_to_spark_dataframe(df_trat1, binning_rules_for_application)
  df_final_binnado.write.parquet(str(BASE_CATEGORIZADA), mode="overwrite")  # sobrescreve a entrada

  # Depois: task "binning_fit" (só DES) e task "binning_transform" (todas as partições)
  base = spark.table(f"{CAT}.gold.base_tratada")
  regras = ajustar_binning(base.where("particao = 'DES'"), variaveis, alvo="target")  # ver ENG-17
  salvar_regras(regras, f"{CAT}.ml.regras_binning", run_id=mlflow.active_run().info.run_id)
  # ... em outra task:
  regras = carregar_regras(f"{CAT}.ml.regras_binning", versao=param_versao)
  aplicar_woe(base, regras).write.mode("overwrite").saveAsTable(f"{CAT}.gold.base_woe")
  ```

- **No Databricks.** Com Delta, a versão anterior continua acessível (`DESCRIBE HISTORY`, `VERSION AS OF`), o que resolve a auditoria sem precisar de cópias. Os relatórios de texto, se ainda forem úteis, devem ser abertos com `"w"` e gravados como artefato da run do MLflow.

#### ENG-03 — Bugs de checkpoint e orquestração por blocos comentados na etapa 04 (alta · P)

- **Problema.** A base final é montada por 7 joins executados à mão, comentando e descomentando blocos, com erros de caminho entre blocos.
- **Evidência.** `pipeline/04_base_final/20250402_Base_Final.py`: hoje só a leitura de tax_registry (l.223-231) e o join 7 (l.423-446) estão ativos; l.257-258 gravam o join 1 em `str(BASE_FINAL)` (raiz, overwrite), mas l.266 lê `BASE_FINAL/base_join_1`; l.346-352 imprimem e **gravam base_join3 em base_join_4**. Entre as 3.038 colunas da base_join_7 (`20241229_Engenharia_c_SPARK_Versao_Final.ipynb` célula 23) não há nenhuma de person_1.
- **Por que importa.** As features de person se perdem em silêncio, e reexecutar o join 1 apaga a pasta BASE_FINAL inteira.
- **Como corrigir.** Uma função de junção única, com seleção explícita de colunas, prefixo por fonte e verificações.

  ```python
  from functools import reduce
  from pyspark.sql import DataFrame, functions as F

  def montar_base(spine: DataFrame, fontes: dict[str, DataFrame]) -> DataFrame:
      """spine: 1 linha por case_id. fontes: {prefixo: df com case_id + features}."""
      n_spine = spine.count()
      for nome, df in fontes.items():
          dup = df.groupBy("case_id").count().where("count > 1").limit(1).count()
          assert dup == 0, f"{nome}: case_id duplicado"
      base = reduce(lambda acc, kv: acc.join(kv[1], "case_id", "left"), fontes.items(), spine)
      assert len({c.lower() for c in base.columns}) == len(base.columns), "colunas duplicadas"
      return base

  base = montar_base(
      spark.table(f"{CAT}.silver.spine"),
      {t: spark.table(f"{CAT}.silver.features_{t}")
       for t in ["applprev", "bureau_a", "bureau_b", "person", "static", "static_cb",
                 "tax_registry", "deposit", "debitcard", "other"]},
  )
  base.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CAT}.gold.base_features")
  assert spark.table(f"{CAT}.gold.base_features").count() == 1_526_659
  ```

- **No Databricks.** Um único plano lógico. O otimizador (AQE) escolhe broadcast ou sort-merge por join; as tabelas de features já têm 1 linha por case_id e poucas colunas, então o custo é pequeno. Sem checkpoints intermediários.

#### ENG-04 — Estado oculto do kernel, saídas que não correspondem ao código e pastas com conteúdo trocado (alta · M)

- **Problema.** Os notebooks foram executados fora de ordem e editados depois das saídas; algumas pastas contêm dados de outra tabela.
- **Evidência.** `FEATURES_FOTO/static_cb/static_cb_201912_combined` tem colunas de tax_registry (`20250316_Left_Tabelas.ipynb` célula 9); no notebook 04 a pasta tax_registry tem as mesmas 102 features de bureau_a1 (`20250317_Base_Final.ipynb` células 9 e 21); quatro notebooks (APPLPREV_1, DEPOSIT, STATICS, STATICS_CB, célula 32) gravam o mesmo `TEMP_DIR/applprev/applprev_202003_1M.parquet`; funções inexistentes (`melt_dataframe`, `pivotar_num_group`, `unpivot_dataframe_advanced`); execution_count fora de ordem (Versao_Final células 6 = 23, 8 = 6, 12 = 24…); célula 0 (`from tgb.config import ...`) com execution_count None nos 16 notebooks da etapa 03 automatizada.
- **Por que importa.** Não se sabe qual código gerou cada checkpoint. O notebook deixa de ser registro metodológico.
- **Como corrigir.** Funções em módulos do pacote `tgb` com testes; notebooks apenas orquestram (parâmetros → chamada de função → gravação); um único script parametrizado por fonte em vez de 9 + 8 + 8 cópias; `nbstripout` no pre-commit.
- **No Databricks.** Todas as execuções oficiais via Job (cada run tem cluster novo, parâmetros e logs guardados); parâmetros e contagens registrados no MLflow (`mlflow.log_params`, `mlflow.log_metrics`). Notebooks interativos ficam só para exploração.

#### ENG-05 — Drop na variável errada no notebook 04 (média · P)

- **Problema / evidência.** `20250317_Base_Final.ipynb` células 13-21: `bureau_b1 = bureau_b2.drop(...)`, `bureau_b1 = person.drop(...)`… enquanto o join usa a tabela original; `target` aparece de 2 a 6 vezes; 106 colunas duplicadas; a célula 22 falha com `[COLUMN_ALREADY_EXISTS] classificationofcontr_13m1m`.
- **Por que importa.** Restrito a um notebook obsoleto (o `.py` faz o drop certo), mas mostra o risco do copiar e colar.
- **Como corrigir / no Databricks.** Resolvido pela função `montar_base` do ENG-03 (as tabelas de features só contêm `case_id` + features, ver DS-33) e pela verificação de nomes duplicados antes de gravar. O Delta também recusa colunas duplicadas na escrita.

#### ENG-06 — union posicional e mergeSchema escondem divergência de esquema (alta · P)

- **Problema.** Empilhamento por posição de coluna e leitura com `mergeSchema` sobre glob misturam versões diferentes dos arquivos sem erro.
- **Evidência.** `20250314_Empilhando_Tabelas.ipynb` célula 9: `reduce(... x.union(y) ...)`; `option('mergeSchema','true')` em 30 ocorrências de 12 `.py` (ex.: `20250402_Base_Final.py:227`); `tax_registry_completa` com nomes de outra versão (`media_amount_4527230A6M`) diferentes dos do VF (`amount_4527230A_media6M`) (Empilhando célula 10).
- **Por que importa.** Arquivos antigos viram colunas extras nulas; fotos com colunas em ordem diferente se misturam; a contagem de colunas (ex.: tax_registry 108) não corresponde a nenhum gerador.
- **Como corrigir.**

  ```python
  # Antes
  completa = reduce(lambda x, y: x.union(y), lista_fotos)                 # posicional
  df = spark.read.option("mergeSchema", "true").parquet(*glob.glob(p))    # aceita qualquer esquema

  # Depois (se ainda houver empilhamento)
  completa = reduce(lambda x, y: x.unionByName(y, allowMissingColumns=False), lista_fotos)
  df = spark.table(f"{CAT}.silver.features_tax_registry")                 # esquema da tabela
  ```

- **No Databricks.** Tabelas Delta aplicam **schema enforcement** por padrão: um `append` com coluna inesperada falha. Evolução de esquema só quando explícita (`mergeSchema` na escrita, conscientemente). Com o desenho point-in-time (ENG-15) o empilhamento por foto deixa de existir.

#### ENG-24 — Escrita sem transação e com particionamento inadequado (média · P)

- **Problema / evidência.** `write.parquet(..., mode='overwrite')` em todos os checkpoints (ex.: `Criando_Base.py:450`, `Tratamento_Categorizacao.py:1076`); a escrita comentada de `Verificando_Safra.py:330-332` sobrescreveria o próprio caminho de entrada; `coalesce(1)` em person_VF; `partitionBy('Data_referencia')` com valor único por arquivo no applvet_VF.
- **Por que importa.** Um overwrite interrompido deixa a base inconsistente; não há histórico para reproduzir a base usada no TCC; escrita serializada em um arquivo.
- **Como corrigir / no Databricks.**

  ```python
  # Antes
  df.write.parquet(str(BASE_MODELAGEM), mode="overwrite")

  # Depois: Delta gerenciado no UC, ACID e com histórico
  (df.write.mode("overwrite").option("overwriteSchema", "true")
     .saveAsTable(f"{CAT}.gold.base_modelagem"))
  ```

  ```sql
  -- tabelas grandes (bronze de credit_bureau_a_2, 188.298.452 linhas)
  ALTER TABLE tcc_credito.bronze.credit_bureau_a_2 CLUSTER BY (case_id);
  OPTIMIZE tcc_credito.bronze.credit_bureau_a_2;
  -- registrar no MLflow a versão exata usada no treino
  -- mlflow.log_input(mlflow.data.load_delta(table_name="tcc_credito.gold.base_modelagem", version=N))
  ```

  Sem `coalesce(1)` nem `partitionBy` por coluna de alta cardinalidade. Para tabelas de até alguns milhões de linhas (spine, gold), nenhum particionamento é necessário; liquid clustering por `case_id` só nas tabelas bronze/silver grandes. Optimized writes e auto compaction são o padrão em tabelas gerenciadas do UC.

#### ENG-25 — Relatórios manuais ou não reproduzíveis (alta · M)

- **Problema / evidência.** `analise_safra.xlsx` é tabela dinâmica manual; abas "Planilha1" manuais em 5 perfis; perfis de base_final gravados em `BASE_FINAL/bureau_b2.xlsx` e movidos/editados à mão; Cramér (`_arquivo/...:1893-1905`) e Pearson (`Correlacao_Pearson.py:797-869`) gerados por código comentado ou arquivado; `metricas_regressao.txt` gravado em `graficos_mse/` mas versionado em `numericas/`; PNGs de ROC/KS de código comentado (`Modelo_Logistico.py:522-546`); `coeficientes_modelo.csv` com 2 casas decimais e sem intercepto.
- **Por que importa.** Os números do TCC não podem ser regenerados a partir do código atual.
- **Como corrigir / no Databricks.** Uma task final `relatorios` que lê tabelas de resultados e gera **todas** as tabelas e figuras do TCC:
  - tabelas Delta em `tcc_credito.relatorios` (`volumetria_safra`, `funil_selecao`, `binning_final`, `coeficientes`, `metricas_particao`, `gini_semana`, `psi_variaveis`, `calibracao_decis`, `faixas_score`);
  - export para `reports/` (CSV com precisão completa, PNG, xlsx se a banca exigir) e como artefatos da run do MLflow (`mlflow.log_table`, `mlflow.log_figure`);
  - opcional: um dashboard AI/BI sobre essas tabelas para acompanhar as execuções.

#### ENG-26 — Modelo não persistido e exportação de score quebrada (alta · P)

- **Problema / evidência.** `Modelo_Logistico.py:481` (CV comentado), l.489 (`pipeline.fit`), l.625 (`cv_model.bestModel.transform(dados)` comentado, `cv_model` inexistente), l.647-650 (write comentado); nenhum `.save()` ou MLflow nos 3 scripts de modelo; `df_scored` do alinhamento não é gravado.
- **Por que importa.** O modelo campeão não pode ser recuperado nem reaplicado; DADOS_COM_SCORE e os PNGs vêm de execuções anteriores.
- **Como corrigir / no Databricks.**

  ```python
  import mlflow
  from mlflow.models import infer_signature

  mlflow.set_registry_uri("databricks-uc")
  mlflow.set_experiment("/Users/<seu_usuario>/tcc_risco_credito")

  with mlflow.start_run(run_name="logistica_woe") as run:
      mlflow.log_params({"monotonic_trend": "auto_asc_desc", "n_variaveis": len(vars_finais),
                         "particao_treino": "DES", "regularizacao": "nenhuma"})
      modelo.fit(X_des, y_des)                                    # sklearn ou statsmodels encapsulado
      assinatura = infer_signature(X_des.head(1000), modelo.predict_proba(X_des.head(1000))[:, 1])
      mlflow.sklearn.log_model(modelo, artifact_path="modelo", signature=assinatura,
                               input_example=X_des.head(5),
                               registered_model_name="tcc_credito.ml.pd_scorecard")

  from mlflow import MlflowClient
  cli = MlflowClient()
  versao = max(int(v.version) for v in cli.search_model_versions("name='tcc_credito.ml.pd_scorecard'"))
  cli.set_registered_model_alias("tcc_credito.ml.pd_scorecard", "champion", versao)
  ```

  O escoramento vira uma tabela Delta `tcc_credito.gold.dados_com_score` com `case_id`, `particao`, `MONTH`, `WEEK_NUM`, `target`, `pd`, `score`, `faixa`, `versao_modelo`, gerada por `mlflow.pyfunc.spark_udf(spark, "models:/tcc_credito.ml.pd_scorecard@champion")`.

#### ENG-29 — Fotos, janelas e rótulos fixos e inconsistentes (média · P)

- **Problema / evidência.** Janela trocada comentando linhas (célula 9 dos personalizados); PERSON grava `person_202003_1M` com `Foto_Janela='202003_3M'`; TAX_REGISTRY grava `_3M` com código de 1M; `generate_periods('201906','202003')` = 10 períodos em Left/Empilhando, 9 fotos em `20250401_Features_Renato.py:33-43`; `Features_Renato.py:50-59, 74` lê 3.0M e grava como 1M.
- **Por que importa.** Rótulos que não batem com o conteúdo; cobertura diferente por fonte.
- **Como corrigir / no Databricks.** Janelas declaradas uma vez (`JANELAS_DIAS = (30, 90, 180, 365)`) em `tgb/config.py` ou como parâmetro do Job; o nome da feature é derivado da janela pela mesma função que a calcula (ver ENG-15). Com features point-in-time, o conceito de "foto" desaparece.

#### ENG-30 — Não determinismo: rand dependente de partição e ordem por set() (média · P)

- **Problema / evidência.** `F.rand(seed=42)` (`20250319_Amostra_Estratificada.ipynb` célula 6) depende do layout das partições; `list(set(...))` define a ordem das colunas em `split_columns_in_types` (`Criando_Base.py:104`; `Tratamento_Categorizacao.py:101, 158-164`) e no StringIndexer/OHE/VectorAssembler (`Modelo_Logistico.py:329`; `Modelo_XGBoost.py:370`).
- **Por que importa.** No Databricks, com outro particionamento, a divisão DES/OOS muda mesmo com seed fixa; índices de features e coeficientes mudam entre execuções (PYTHONHASHSEED).
- **Como corrigir / no Databricks.** Partição por hash de `case_id`, gravada uma vez em tabela (código em 4.0); listas sempre `sorted(...)` e vindas de um contrato de features registrado como artefato da run.

### 3.2 Qualidade de código e testes

#### ENG-07 — Sem testes, expectations, CI ou checagens de unicidade/cobertura (alta · M)

- **Problema / evidência.** Não há `tests/` nem `.github/`; nenhum `assert` de unicidade antes dos joins (`20250401_Juntando_applprev.py:45-46`, `20250402_Base_Final.py:250-438`, `20250531_Verificando_Safra.py:208-212`); tabelas com 0 linhas gravadas sem alerta (static_cb_VF e tax_registry_VF em 2019-06/07/08; bureau_b2_VF 1M 2019-08).
- **Por que importa.** DS-01 (explosão de linhas), ENG-03 e ENG-13 passaram despercebidos.
- **Como corrigir.** Três camadas:
  1. **Testes unitários** (pytest + SparkSession local ou `pyspark.testing.assertDataFrameEqual`) para cada função de `tgb`, com DataFrames pequenos e casos de borda (nulos, constantes, uma linha por caso, evento no dia da decisão).
  2. **Testes de dados** que falham a task:

     ```python
     def checar_tabela_features(df, nome, n_spine=1_526_659):
         n, n_dist = df.agg(F.count("*"), F.countDistinct("case_id")).first()
         assert n == n_dist, f"{nome}: {n - n_dist} linhas duplicadas por case_id"
         assert n <= n_spine, f"{nome}: mais linhas que a spine"

     def checar_point_in_time(eventos, nome):
         # eventos: tabela longa já unida à spine, com dt_evento e date_decision
         vaz = eventos.where("dt_evento >= date_decision").limit(1).count()
         assert vaz == 0, f"{nome}: evento na data da decisão ou depois"
     ```

  3. **Lint e CI**: ruff + pytest no GitHub Actions; `databricks bundle validate` no CI.
- **No Databricks.** Se parte do pipeline for escrita como Lakeflow Declarative Pipelines, use expectations (`@dlt.expect_or_fail("pk_unica", "...")`, ou o equivalente no módulo `pyspark.pipelines` nas versões novas). Em Jobs comuns, os `assert` acima bastam. Restrições informativas no UC: `ALTER TABLE ... ADD CONSTRAINT pk PRIMARY KEY (case_id)` (informativa, não aplicada) e `CHECK` constraints (aplicadas) para regras simples.

#### ENG-08 — Código duplicado e sem modularização (alta · G)

- **Problema / evidência.** `src/tgb` só tem `__init__.py` e `config.py`. `split_columns_in_types` em 12 arquivos; `validate_params` em 8; `perfil_colunas_categoricas` em 7; `calcular_ks` em 4; listas `var_num` (118) e `var_cat` copiadas em 6 arquivos (~242 linhas); célula 6 idêntica nos 9 notebooks personalizados (628 linhas); biblioteca de ~850 linhas copiada em 13 notebooks automatizados; `20241008_Engenharia_Dados.ipynb` = `_POLARS.ipynb`.
- **Por que importa.** Correções não se propagam (o espaço em `'description_5085714M3M '` está em 3 arquivos; o sinal das datas varia por cópia).
- **Como corrigir / no Databricks.** Estrutura de pacote proposta na seção 5.3. O pacote é instalado no Job como wheel construída pelo bundle, ou importado do Git folder (`sys.path` apontando para `src/`). Metadados de features (fonte, família, janela, tipo, descrição) numa tabela Delta `tcc_credito.ml.contrato_features` ou num YAML versionado.

#### ENG-22 — Tipagem por igualdade de DataType e listas de colunas fixas (média · P)

- **Problema / evidência.** `split_columns_in_types` (ex.: `Tratamento_Categorizacao.py:106-127`) testa `dataType in [T.DoubleType(), T.DecimalType(), ...]`: Integer/Long/Boolean caem em "outros" e só `Decimal(10,0)` casa; daí as listas manuais var_num (118) e var_cat (2).
- **Por que importa.** Variável nova pode sair da análise sem aviso.
- **Como corrigir.**

  ```python
  from pyspark.sql.types import NumericType, StringType, BooleanType, DateType, TimestampType

  def tipos(df, excluir=("case_id", "target", "particao", "MONTH", "WEEK_NUM", "date_decision")):
      num, cat, dat = [], [], []
      for f in df.schema.fields:
          if f.name in excluir:
              continue
          if isinstance(f.dataType, (NumericType,)) and not isinstance(f.dataType, BooleanType):
              num.append(f.name)
          elif isinstance(f.dataType, (StringType, BooleanType)):
              cat.append(f.name)
          elif isinstance(f.dataType, (DateType, TimestampType)):
              dat.append(f.name)
      return sorted(num), sorted(cat), sorted(dat)
  ```

  O tipo semântico vem do contrato de features (por exemplo, sufixo `M` = categórica mascarada, `D` = data, `P` = DPD, `A` = valor, conforme `docs/feature_definitions.csv`), com override por coluna.

#### ENG-23 — Nomes com "." e tipos de chave inconsistentes (média · P)

- **Problema / evidência.** Nomes como `0_Media__mainoccupationinc_437A_6.0M` causam AnalysisException (`Versao_Final.ipynb` célula 26); `Data_referencia` é STRING nas features e DATE na amostra; `20250402_Base_Final.py:71-73` usa o mês também como dia em `concat_ws`; `month/week_num` minúsculos nas features vs `MONTH/WEEK_NUM` na amostra.
- **Como corrigir.**

  ```python
  # Antes (20250402_Base_Final.py:71-73)
  last_day(concat_ws("-", col("month").substr(1, 4), col("month").substr(5, 2),
                     col("month").substr(5, 2)).cast("date"))

  # Depois (se ainda for necessário um "último dia do mês")
  F.last_day(F.to_date(F.col("MONTH").cast("string"), "yyyyMM"))
  ```

  Nomes em snake_case sem ponto, gerados por função (`f"{fonte}_{agregacao}_{variavel}_{janela}d"`); datas como DATE desde o bronze; chaves NOT NULL.
- **No Databricks.** Tabelas com DDL explícito e comentários (`COMMENT ON COLUMN`). Column mapping do Delta aceita caracteres especiais, mas não vale a pena: padronize os nomes.

#### ENG-27 — Bugs pontuais em funções de perfil e de features (média · M)

- **Evidência (seleção).** V2 célula 14 calcula limites como **média** ± 1,5·IQR; Versão Final célula 6 usa `unidecode` sem import; `classificar_variaveis_npl` com `col_name[-3]` devolve "Unknown" para nomes brutos e mapeia L → categórica, T → numérica (há L numéricas, como `days120_123L`, e T categóricas, como `riskassesment_302T`); histogramas excluem o valor máximo; estatísticas de colunas 100% nulas preenchidas com 0,0; `STATICS_cb_AUT` célula 10 faz `LEFT JOIN` com `B.*` (case_id nulo em 551.654 × 25); `tax_registry_VF` célula 6 faz `join(df_features.drop(row_col), on=row_col)`.
- **Como corrigir / no Databricks.** As funções de perfil são substituídas por uma agregação vetorizada (ENG-11); as de features, pela agregação point-in-time (ENG-15). Testes unitários cobrindo nulos, constantes, limites e múltiplas variáveis. Estatística indefinida = `null`, nunca 0.

#### ENG-28 — Bugs pontuais nos scripts de modelagem e alinhamento (média · P)

- **Evidência.** `'description_5085714M3M '` com espaço em `exc_cat` (`Modelo_Logistico.py:317`, `Modelo_XGBoost.py:358`, `ajustado2_trat.py:670`), por isso a coluna entra no modelo (`coeficientes_modelo.csv:670`); histograma do alinhamento sobre `df` em vez de `df_scored` (`20250702_Alinhamento_de_Modelo.py:375`); logit sem proteção para p ∈ {0, 1} (l.344); `evaluator.getMetric`, `getMaxDepth/getNEstimators/getLearningRate` e `getFeatureImportances` inexistentes no xgboost.spark (`Modelo_XGBoost.py:318, 492-494, 526`); `BinaryClassificationMetrics` importado de `pyspark.ml.evaluation` (`ajustado2_trat.py:833`); rótulos "Bons/Maus" invertidos nos gráficos do XGBoost (o KS numérico está correto).
- **Como corrigir.**

  ```python
  # Listas de exclusão: normalizar e validar
  exc_cat = [c.strip() for c in exc_cat]
  faltando = sorted(set(exc_cat) - set(df.columns))
  assert not faltando, f"colunas de exclusão inexistentes: {faltando}"

  # Logit protegido
  p = F.least(F.greatest(F.col("pd"), F.lit(1e-6)), F.lit(1 - 1e-6))
  df = df.withColumn("logit", F.log(p / (1 - p)))

  # Probabilidade da classe 1 sem UDF Python
  from pyspark.ml.functions import vector_to_array
  df = df.withColumn("pd", vector_to_array("probability")[1])

  # Importâncias do xgboost.spark
  imp = modelo_xgb.get_booster().get_score(importance_type="gain")   # chaves f0, f1, ...
  nomes = {f"f{i}": n for i, n in enumerate(colunas_features)}
  ```

#### ENG-35 — Código morto, exploratórios misturados e scripts de referência com bugs (baixa · P)

- **Evidência.** Funções nunca chamadas (`Tratamento_Categorizacao.py` l.171, 181, 407, 666; `exit()` na l.1061; `processar_lote` em 7 notebooks); imports não usados (optbinning, GBTRegressor, ChiSquareTest…); `df_dev`/`df_oos` não usados; scripts de referência com bugs se reaproveitados (`_referencias/scripts_renato/Raw_to_bronzr.py:47-48`, `Model.py:48-60`, `rotinas_engenharia.py:178-179`).
- **Como corrigir.** Na refatoração, o código novo nasce limpo; o antigo vai para `pipeline/_legado/` com um README dizendo o que cada arquivo fez. Ruff (`F401`, `F841`) no CI.

### 3.3 Performance

> Princípios gerais no Databricks: (1) **ler uma vez, agregar uma vez, gravar uma vez**; (2) nada de dados de linha no driver (`collect`, `toPandas`, `rdd.flatMap`), salvo tabelas já resumidas; (3) uma única projeção (`select`/`withColumns`) em vez de loops de `withColumn`; (4) Delta + AQE + Photon fazem o resto; (5) em **serverless** as APIs RDD (`.rdd`, `sparkContext`) não estão disponíveis e as de cache têm restrições, o que é mais um motivo para materializar em Delta e evitar `rdd`.

#### ENG-15 — Cálculo foto × janela com pivot/unpivot circular e releitura dos brutos (alta · G)

- **Problema.** Para cada fonte, os notebooks recalculam tudo por foto (10) × janela (3), relendo os brutos e a `train_base`, com pivot por `num_group1`, depois juntam as janelas (full join), empilham as fotos e juntam à amostra.
- **Evidência.** Pivot → stack → groupBy por variável com outer join (`20250309_Features_bureau_b2_VF.ipynb` célula 6; `bureau_a1_VF` célula 8: 23 pivots × 30 combinações); `APPLVET_AUT` célula 16 com 480 jobs (10 fotos × 3 períodos × 16 colunas) sobre 6.525.979 linhas, sem cache e sem restringir à coorte; os mesmos dados são materializados 4 vezes (TEMP_DIR → FEATURES_JANELA → FEATURES_FOTO → FEATURES_COMPLETAS); ~82% das 5.413.133 linhas por tabela são descartadas no join final; person_VF levou ~78 min para gerar de 10 a 6.726 linhas.
- **Por que importa.** É o maior custo do projeto e a origem de DS-02, DS-13, DS-14, DS-15, DS-16 e DS-32. Também está entre os mecanismos prováveis de DS-01: a chave (case_id, Data_referencia) por foto não é única em algumas tabelas, e a causa exata ainda precisa ser confirmada (dúvida 10 da seção 7).
- **Como corrigir.** **Uma passagem por fonte**: unir a tabela longa à spine, filtrar eventos anteriores à decisão e calcular todas as janelas na mesma agregação com expressões condicionais. Exemplo para `applprev_1` (colunas reais da base):

  ```python
  from pyspark.sql import functions as F

  JANELAS = (30, 90, 180, 365)

  def features_point_in_time(eventos, spine, col_data, numericas, categoricas, prefixo,
                             janelas=JANELAS):
      """eventos: tabela longa (case_id, num_group1, ...). Retorna 1 linha por case_id."""
      j = (eventos
           .select("case_id", "num_group1", F.to_date(col_data).alias("dt_evento"),
                   *numericas, *categoricas)
           .join(spine.select("case_id", "date_decision"), "case_id")      # AQE decide broadcast
           .where(F.col("dt_evento") < F.col("date_decision"))             # point-in-time
           .withColumn("dias", F.datediff("date_decision", "dt_evento")))

      aggs = [F.count(F.lit(1)).alias(f"{prefixo}_qtd_total"),
              F.min("dias").alias(f"{prefixo}_dias_desde_ultimo"),
              F.max("dias").alias(f"{prefixo}_dias_desde_primeiro")]
      for c in categoricas:   # valor do registro mais recente (determinístico, ver DS-17)
          aggs.append(F.max_by(c, F.struct("dt_evento", "num_group1")).alias(f"{prefixo}_{c}_ultimo"))
      for n in janelas:
          na_janela = F.col("dias") <= n
          aggs.append(F.count(F.when(na_janela, 1)).alias(f"{prefixo}_qtd_{n}d"))
          for c in numericas:
              x = F.when(na_janela, F.col(c))
              aggs += [F.max(x).alias(f"{prefixo}_{c}_max_{n}d"),
                       F.avg(x).alias(f"{prefixo}_{c}_media_{n}d")]
      feats = j.groupBy("case_id").agg(*aggs)
      return spine.select("case_id").join(feats, "case_id", "left")       # 1 linha por caso

  spine = spark.table(f"{CAT}.silver.spine")              # case_id, date_decision, MONTH, WEEK_NUM
  applprev = spark.table(f"{CAT}.bronze.applprev_1")
  f_applprev = features_point_in_time(
      applprev, spine, col_data="creationdate_885D",
      numericas=["actualdpd_943P", "annuity_853A", "credamount_590A", "downpmt_134A",
                 "mainoccupationinc_437A"],
      categoricas=["status_219L", "rejectreason_755M", "cancelreason_3545846M", "credtype_587L"],
      prefixo="applprev")
  f_applprev.write.mode("overwrite").saveAsTable(f"{CAT}.silver.features_applprev")
  ```

  Observações: a lista de variáveis acima é ilustrativa; a escolha final deve vir da EDA (cobertura e IV em DES). A coluna de data do evento de cada tabela precisa ser definida e documentada (dúvidas 13 e 17 da seção 7). Para tabelas depth 2 (`credit_bureau_a_2`, `credit_bureau_b_2`, `applprev_2`, `person_2`), agregar em dois níveis: primeiro por `(case_id, num_group1)` (contrato), depois por `case_id`.

- **No Databricks.** Tabelas bronze com liquid clustering por `case_id` reduzem o shuffle do join e da agregação; Photon acelera `groupBy`/`agg` com expressões nativas (não use UDF Python aqui); AQE trata skew. A spine tem 1.526.659 linhas e 2 colunas: costuma caber em broadcast, mas deixe o AQE decidir (ou force `F.broadcast(spine)` se o plano mostrar sort-merge com skew).

#### ENG-16 — Lotes por LIMIT/OFFSET + union no applvet_VF (crítica para o script · P)

- **Problema / evidência.** `20250309_Features_applvet_VF.ipynb` célula 9: `ORDER BY case_id LIMIT 5000 OFFSET {offset}` e `temp_result = temp_result.union(features)`; 102.655 registros em 21 lotes (09:34:15 → 10:03:39); o `count()` final travou ~13 min até o KeyboardInterrupt às 10:16:53. Nenhuma combinação concluída.
- **Por que importa.** Cada lote reordena a tabela inteira; os lotes cortam linhas, não case_id (agregados parciais duplicados); o plano cresce a cada union.
- **Como corrigir / no Databricks.** Eliminar lotes manuais. A agregação de ENG-15 processa as 6.525.979 linhas de applprev_1 numa única etapa distribuída. Para monitorar memória, use o Spark UI e as métricas do cluster, não a memória do processo Python (`log_memory_usage`).

#### ENG-17 — Coleta no driver (toPandas/collect/UDF/Window global) (alta · M)

- **Problema / evidência.** Gravação via `toPandas()` + `pandas.to_parquet` (personalizados célula 32; `statics_VF`, `statics_cb_VF`, `tax_registry_VF` célula 8; loops AUT até 619.334 linhas); binning com `rdd.flatMap(...).collect()` de x e y separados para cada uma das 234 variáveis (`Tratamento_Categorizacao.py:230-231`; 468 jobs, ~1,54 bilhão de valores); KS com UDF Python e `Window.orderBy(desc('prob_1'))` sem partição (`Modelo_Logistico.py:190-226`); `toPandas` do teste inteiro nos gráficos (`Modelo_Logistico.py:238`).
- **Por que importa.** Gargalo serial e risco de OOM; `.rdd` não funciona em serverless.
- **Como corrigir.**

  **(a) Gravação**: sempre `df.write.saveAsTable(...)` direto do Spark.

  **(b) Binning sem coletar linhas**: três opções, da mais simples para a mais escalável.

  - *Opção 1, coleta colunar única da DES*: com uma linha por case_id, a DES tem cerca de 750 mil linhas (70% de 1.070.762 no desenho recomendado em 4.0). Um `toPandas()` **único** das variáveis candidatas + target via Arrow é viável num driver de memória média, e o `BinningProcess` do optbinning ajusta todas de uma vez:

    ```python
    from optbinning import BinningProcess

    pdf = (spark.table(f"{CAT}.gold.base_features")
           .where("particao = 'DES'")
           .select("target", *candidatas)
           .toPandas())                                            # uma coleta, colunar (Arrow)

    bp = BinningProcess(
        variable_names=candidatas,
        categorical_variables=categoricas,
        binning_fit_params={v: {"monotonic_trend": "auto_asc_desc"} for v in numericas_monot},
        min_bin_size=0.05, max_pvalue=0.05, max_pvalue_policy="consecutive",
        special_codes=None,                                       # sentinelas já viraram nulo (DS-31)
    )
    bp.fit(pdf[candidatas], pdf["target"].values)
    resumo = bp.summary()                                         # IV, Gini, status por variável
    ```

  - *Opção 2, pré-agregação no Spark + `sample_weight`*: calcular pré-bins por quantis em DES (`percentile_approx(col, array(...), 10000)`), contar eventos e não eventos por pré-bin no Spark (uma agregação para todas as variáveis, via `unpivot`) e ajustar o `OptimalBinning` no driver sobre essas contagens com `fit(x, y, sample_weight=...)`. Os cortes ficam restritos às bordas dos pré-bins, o que equivale ao `min_prebin_size`.

    ```python
    longo = (des.select("case_id", "target", *numericas)
               .unpivot(["case_id", "target"], numericas, "variavel", "valor"))
    # pre_bins: tabela (variavel, limite_inf, limite_sup, pre_bin) vinda de percentile_approx
    cont = (longo.join(F.broadcast(pre_bins),
                       (longo.variavel == pre_bins.variavel) &
                       (longo.valor >= pre_bins.limite_inf) & (longo.valor < pre_bins.limite_sup), "left")
                 .groupBy(longo.variavel, "pre_bin", "valor_repr", "target").count())
    # no driver, por variável: x = valor_repr, y = target, sample_weight = count
    ```

  - *Opção 3, sketches distribuídos*: `optbinning` tem `OptimalBinningSketch` e `BinningProcessSketch` (sketch GK ou t-digest), que aceitam dados em partes (`add`) e se combinam (`merge`). No Databricks, gere um sketch por partição com `mapInPandas` (compatível com serverless, ao contrário de `rdd.mapPartitions`) e combine no driver:

    ```python
    import pickle, pandas as pd
    from optbinning import BinningProcessSketch

    def sketch_por_particao(iterador):
        bps = BinningProcessSketch(variable_names=candidatas, sketch="gk", eps=1e-4)
        for pdf in iterador:
            bps.add(pdf[candidatas], pdf["target"])
        yield pd.DataFrame({"sk": [pickle.dumps(bps)]})

    partes = (des.select("target", *candidatas)
                 .mapInPandas(sketch_por_particao, "sk binary")
                 .collect())                                   # 1 objeto pequeno por partição
    bps = pickle.loads(partes[0].sk)
    for p in partes[1:]:
        bps.merge(pickle.loads(p.sk))
    bps.solve()
    ```

    Verifique na versão instalada do optbinning os parâmetros aceitos pelo `BinningProcessSketch` (por exemplo, `binning_fit_params` com `monotonic_trend`).

  **(c) Métricas sem UDF nem Window global**: ver o código de avaliação em 4.6 (KS por scores distintos, AUC com `BinaryClassificationEvaluator`, ou `toPandas` de só 3 colunas, aceitável para 1,5 milhão de linhas).

  **(d) Gráficos**: gerados a partir de tabelas resumidas (decis, curva ROC em 1.000 pontos), nunca do teste inteiro.

- **No Databricks.** Exceção consciente: coletar **tabelas pequenas e resumidas** (contagens por bin, métricas por safra) ou uma amostra colunar de DES é aceitável e mais simples. O que deve sumir é a coleta repetida de dados linha a linha.

#### ENG-18 — Ações repetidas sem cache, ORDER BY global e withColumn em loop (média · P)

- **Problema / evidência.** Nenhum `cache()`/`persist()` nos 11 protótipos; `ORDER BY case_id DESC` sem efeito (célula 12 dos personalizados; `bureau_a1_VF`/`bureau_b2_VF` célula 8; `APPLVET_AUT` célula 11); `withColumnRenamed` em loop para sufixos; **234 `withColumn` em loop** no binning (`Tratamento_Categorizacao.py:543-662`); `count()` a cada join; `randomSplit` sem cache (`Modelo_Logistico.py:370`); `persist(DISK_ONLY)` sem `unpersist` (`bureau_a1_VF`; `Features_Renato.py:72`).
- **Como corrigir.**

  ```python
  # Antes: um withColumn por variável (234 projeções encadeadas no plano)
  for col_name, regras in all_binning_rules.items():
      df_binned = df_binned.withColumn(f"{col_name}_binned", expr_case_when(col_name, regras))

  # Depois: uma única projeção
  df_woe = df.select("case_id", "particao", "target",
                     *[expr_woe(c, regras[c]).alias(f"{c}_woe") for c in sorted(regras)])

  # Renomear sufixos: um select/toDF em vez de withColumnRenamed em loop
  df = df.toDF(*[novo_nome(c) for c in df.columns])
  # ou: df = df.withColumnsRenamed({c: novo_nome(c) for c in df.columns})   # Spark 3.4+
  ```

  Remover `count()`/`show()` de diagnóstico (a contagem de linhas gravadas aparece em `DESCRIBE HISTORY`, campo `operationMetrics.numOutputRows`); remover `ORDER BY` sem efeito; quando um DataFrame for reutilizado várias vezes, gravá-lo como tabela intermediária.
- **No Databricks.** Em clusters clássicos, `cache()` com `unpersist()` explícito funciona; em serverless, prefira materializar em Delta. O disk cache do Databricks já acelera releituras de tabelas Delta.

#### ENG-19 — Loops pareados (Cramér, Pearson, regressões) com dezenas de milhares de jobs (alta · M)

- **Problema / evidência.** V de Cramér: 5 ações por par em 36.856 pares ≈ 184 mil jobs (`Cramer_IV.py:236-312`); Pearson: até 5 ações por par em 27.261 pares ≈ 119 mil jobs (`Correlacao_Pearson.py:338-421`); regressões: count + fit + 2 avaliações por variável, ~1.000 jobs (`Importancia_var_Numericas.py:296-333`).
- **Por que importa.** Horas ou dias para estatísticas que estão enviesadas (DS-08) ou são pouco úteis (DS-23).
- **Como corrigir.**

  ```python
  # Correlação entre os WoE (ou numéricas imputadas) da DES: uma única agregação
  from pyspark.ml.feature import VectorAssembler
  from pyspark.ml.stat import Correlation

  vec = VectorAssembler(inputCols=cols_woe, outputCol="v").transform(des.select(cols_woe))
  matriz = Correlation.corr(vec, "v", method="pearson").head()[0].toArray()   # k x k no driver

  # Spearman na escala bruta: method="spearman" (mais caro; use só nas candidatas)

  # V de Cramér entre variáveis binadas: contingências de todos os pares em uma agregação
  longo = des.select("case_id", *[F.col(c).cast("string").alias(c) for c in cols_bin]) \
             .unpivot("case_id", cols_bin, "var", "cat") \
             .fillna({"cat": "Missing"})
  pares = (longo.alias("a").join(longo.alias("b"), "case_id")
                .where(F.col("a.var") < F.col("b.var"))
                .groupBy("a.var", "b.var", "a.cat", "b.cat").count())
  ```

  O self-join acima cresce com k² × n; use-o só depois do filtro por IV (dezenas de variáveis, não 272). Para muitas variáveis, prefira a correlação entre WoE (uma matriz k × k) como medida de redundância (DS-25). O qui-quadrado e o V corrigido (DS-24) são calculados no driver sobre as contingências agregadas (`scipy.stats.contingency.association(tabela, method="cramer", correction=...)`, ou a correção de Bergsma implementada à mão).
- **No Databricks.** Poucas agregações grandes aproveitam Photon e o paralelismo do cluster; resultados em `tcc_credito.relatorios.associacoes` (var_a, var_b, medida, valor, n).

#### ENG-20 — Base larga, joins sequenciais com checkpoint e broadcast desligado (alta · M)

- **Problema / evidência.** O pivot de `num_group1` em `APPLVET_AUT` célula 6 gera 2.620 colunas de applprev (grupos 0..19 × 7 métricas × 16 colunas × 3 janelas); `20250402_Base_Final.py` faz 7 left joins, cada um com write + glob + mergeSchema + count (l.244-446); `autoBroadcastJoinThreshold=-1` em `Features_Renato.py:25` e `Juntando_applprev.py:25`. Só ~272 das 3.038 colunas sobrevivem ao corte de nulos.
- **Como corrigir / no Databricks.** Features enxutas por fonte (ENG-15, sem pivot por `num_group1`), filtro de cobertura e variância **na tabela de features** antes dos joins, join único (ENG-03), sem mexer em `autoBroadcastJoinThreshold`. No Databricks, AQE vem ligado e converte joins em broadcast em tempo de execução quando um lado é pequeno; Photon acelera hash joins.

#### ENG-21 — Regras de binning persistidas como texto e relidas por regex (média · P)

- **Problema / evidência.** `Tratamento_Categorizacao.py:214` (append), `:277` (`print(build())`), `:293-405` (regex DOTALL); limites com 2 casas decimais.
- **Por que importa.** A aplicação pode divergir do ajuste; uma mudança de formato do optbinning ou do pandas quebra o parse.
- **Como corrigir.**

  ```python
  import json

  def regras_de(optb):
      """Extrai cortes e WoE na ordem dos bins (convenção do optbinning)."""
      tab = optb.binning_table.build()          # linhas: bins, "Special", "Missing" (coluna Bin), Totals
      n_bins = len(optb.splits) + 1
      linha_missing = tab.loc[tab["Bin"].astype(str) == "Missing", "WoE"]
      return {
          "splits": [float(s) for s in optb.splits],               # precisão completa
          "woe_bins": tab["WoE"].iloc[:n_bins].astype(float).tolist(),
          "woe_missing": float(linha_missing.iloc[0]) if len(linha_missing) else 0.0,
          "status": optb.status,
      }

  regras = {v: regras_de(bp.get_binned_variable(v)) for v in bp.get_support(names=True)}
  mlflow.log_dict(regras, "regras_binning.json")                   # artefato da run

  def expr_woe(c, r):
      e = F.when(F.col(c).isNull(), F.lit(r["woe_missing"]))
      for s, w in zip(r["splits"], r["woe_bins"][:-1]):
          e = e.when(F.col(c) < F.lit(s), F.lit(w))                 # bins (-inf, s0), [s0, s1), ...
      return e.otherwise(F.lit(r["woe_bins"][-1]))
  ```

  Confira, com uma amostra, que `expr_woe` no Spark reproduz `bp.transform(X, metric="woe")` (teste unitário). Para categóricas, as regras são mapas categoria → WoE com um WoE para categorias não vistas.
- **No Databricks.** Regras como artefato JSON da run do MLflow e também como tabela Delta `tcc_credito.ml.regras_binning` (variavel, bin, limite_inf, limite_sup, woe, n, taxa_evento, versao). O `BinningProcess` inteiro pode ir como artefato (`bp.save("bp.pkl")` + `mlflow.log_artifact`).

#### ENG-11 — Perfilamento coluna a coluna com várias varreduras sem cache (alta · M)

- **Problema / evidência.** `20241229_Engenharia_c_SPARK_Versao_Final.ipynb` célula 6: por coluna numérica, `filter(isNotNull).count()`, `select(percentile_approx).first()`, `select(outliers).first()`, `collect` de min/max/média e um select com 60 `F.sum(when)` para o histograma (~5 jobs por coluna; ~14,7 mil jobs se aplicado às 2.943 numéricas da base_join_7); perfil categórico com um select por coluna unido por `reduce(DataFrame.unionAll)`.
- **Como corrigir.**

  ```python
  def perfil_numerico(df, cols, probs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99), acc=10_000):
      aggs = []
      for c in cols:
          aggs += [F.count(c).alias(f"{c}__n"),
                   F.avg(c).alias(f"{c}__media"),
                   F.stddev(c).alias(f"{c}__dp"),
                   F.min(c).alias(f"{c}__min"),
                   F.max(c).alias(f"{c}__max"),
                   F.percentile_approx(c, list(probs), acc).alias(f"{c}__q"),
                   F.approx_count_distinct(c).alias(f"{c}__distintos")]
      linha = df.agg(F.count(F.lit(1)).alias("__total"), *aggs).first().asDict()
      # converter 'linha' em tabela longa (variavel, estatistica, valor) e gravar em Delta
      return linha
  ```

  Em lotes de ~200 colunas por agregação quando forem milhares. Histogramas só para as variáveis escolhidas, a partir dos quantis (`Bucketizer`) ou de `histogram_numeric`.
- **No Databricks.** `dbutils.data.summarize(df, precise=True)` para EDA rápida; perfis gravados em `tcc_credito.eda.perfil_variaveis` (tabela, variavel, safra, estatistica, valor) e visualizados num dashboard AI/BI. Lakehouse Monitoring (perfil de snapshot) também gera esse tipo de estatística por tabela.

#### ENG-12 — Leitura CSV com inferSchema, conversão via pandas e leitura arquivo a arquivo (média · P)

- **Problema / evidência.** `spark.read.csv(inferSchema=True)` (c_SPARK célula 6, V2 célula 7, copia_raiz célula 8, com `encoding` UTF-8 sobrescrito por ISO-8859-1); V2 célula 4 converte com `pd.read_csv` sem dtype; os 11 CSV de credit_bureau_a_2 lidos um a um com `count()` e `union` em loop. O ganho real do parquet sobre o CSV foi de **~6,8×** (≈ 221 min contra ≈ 32,6 min), não 10× (ver ENG-33).
- **Como corrigir / no Databricks.** Usar só os **parquet oficiais**; ingerir cada fonte uma vez em Delta bronze com esquema explícito.

  ```python
  # Arquivos do Kaggle num Volume do UC
  RAW = "/Volumes/tcc_credito/bronze/kaggle_raw/parquet_files/train"

  def ingerir(prefixo: str, tabela: str):
      df = spark.read.parquet(f"{RAW}/train_{prefixo}*.parquet")   # vários arquivos, uma leitura
      df = padronizar_tipos(df)          # D -> DATE; P/A -> DOUBLE; M -> STRING (ver contrato)
      (df.write.mode("overwrite").option("overwriteSchema", "true")
         .saveAsTable(f"tcc_credito.bronze.{tabela}"))

  ingerir("credit_bureau_a_2_", "credit_bureau_a_2")   # 11 arquivos, 188.298.452 linhas
  ingerir("static_0_", "static_0")                     # prefixo exato: não pega static_cb_0 (ENG-14)
  ```

  Se houver divergência de tipos entre as partes de uma mesma tabela, ler parte a parte, aplicar `padronizar_tipos` e unir com `unionByName`. Validar as contagens contra o inventário (`credit_bureau_a_2` = 188.298.452; `static_0` = 1.526.659). Remover RAW_CSV_TRAIN do fluxo.

#### Resumo de performance: antes e depois

| Operação | Hoje (evidência) | Proposta |
|---|---|---|
| Features por fonte | 10 fotos × 3 janelas, releitura dos brutos, pivot/unpivot, 4 materializações | 1 join à spine + 1 `groupBy` com janelas condicionais, 1 tabela Delta |
| applprev | 480 jobs/diretórios (APPLVET_AUT célula 16); versão "final" travou | mesma agregação de ENG-15 |
| Base final | 7 joins com write + glob + mergeSchema + count | 1 plano de joins sobre tabelas de 1 linha por caso |
| Perfis | ~5 jobs por coluna | 1 agregação por lote de colunas |
| Binning | 468 `collect` | 1 coleta colunar de DES, pré-agregação ou sketches |
| Aplicação do binning | 234 `withColumn` em loop, regras via regex | 1 `select` com expressões a partir de JSON |
| Cramér / Pearson | ~184 mil / ~119 mil jobs | `Correlation.corr` e contingências em lote, só nas candidatas |
| KS | UDF + Window global sem partição | agregação por scores distintos ou `toPandas` de 3 colunas |

### 3.4 Ingestão e qualidade das fontes

#### ENG-13 — Glob de tax_registry mistura a/b/c (b e c descartados) (alta · P)

- **Problema / evidência.** `glob('train_tax_registry_*.parquet')` + `spark.read.parquet(*arquivos)` sem mergeSchema (`20250305_Features_TAX_REGISTRY.ipynb` célula 10; `20250309_Features_tax_registry_VF.ipynb` célula 8) → 7.727.503 linhas × 5 colunas com o esquema de a_1 (3.275.770 + 1.107.933 + 3.343.800). As colunas próprias de b (`deductiondate`, `amount_4917619A`) e de c (`pmtamount`, `processingdate`, `employername`) nunca são usadas.
- **Como corrigir / no Databricks.** Três tabelas bronze (`tax_registry_a_1`, `tax_registry_b_1`, `tax_registry_c_1`), cada uma com seu esquema; na silver, harmonização explícita (por exemplo, `valor`, `data_registro`, `fonte` ∈ {a, b, c}) antes da agregação point-in-time. Lembre que `recorddate_4527225D` de tax_registry_a vai de 2019-09 a 2020-10 (perfil `tax_registry_a.xlsx`): a cobertura por safra precisa ser medida (DS-06).

#### ENG-14 — Perfil de static contaminado por static_cb (média · P)

- **Problema / evidência.** `reports/01_engenharia_dados/perfis/bases_iniciais/static.xlsx`: 3.027.135 linhas = 1.526.659 + 1.500.476; `annuity_780A`, `credamount_770A` como texto com 1.500.476 nulos (49,57%); 0 de 83 numéricas "Eleitas". A aba "02 - Processamento" de `docs/20241008_Projeto_TGA.xlsx` repete os tipos contaminados.
- **Como corrigir / no Databricks.** Ingestão por prefixo exato (`train_static_0_*`, ver ENG-12) com checagem `count == 1.526.659` e unicidade de case_id nas tabelas depth 0; refazer o perfil e a tipologia de static a partir da bronze.

### 3.5 Ambiente, repositório e documentação

#### ENG-09 — Dependências sem versão e ambiente divergente (alta · P)

- **Problema / evidência.** `requirements.txt:2-22` sem versões; `pyproject.toml` sem `dependencies`; tracebacks com Python 3.11 (Versao_Final célula 12) e `src/tgb/__pycache__` com cpython-313.
- **Como corrigir / no Databricks.** Declarar as dependências no `pyproject.toml` com versões fixadas (lockfile com `uv lock` ou `pip-tools`), **sem pyspark nem mlflow** (já vêm no runtime). Escolher um único ambiente de execução: um **Databricks Runtime ML LTS** em job cluster clássico, ou o **ambiente serverless** com versão fixada, e registrar a escolha no README. As bibliotecas extras (optbinning, statsmodels, shap) entram no `environments` do Job (seção 5.4). Para desenvolvimento local, `databricks-connect` na mesma versão do runtime.

#### ENG-10 — SparkSession local, glob local e caminhos absolutos (média · P)

- **Problema / evidência.** Builder com `spark.driver.port=50001`, `spark.driver.host=localhost`, memória fixa e `dynamicAllocation=false` em 12 `.py` (ex.: `20250402_Base_Final.py:45-57`, `Modelo_Logistico.py:57-69`); leitura por `glob.glob + os.path.join` (ex.: `20250402_Base_Final.py:223-227`); caminhos absolutos (`20250122_Information_Value_WOE.ipynb` célula 5; `20241008_Engenharia_Dados_SPARK.ipynb` células 1 e 4); `from pyspark.sql.functions import count, col, sum, round, when` sombreia builtins.
- **Como corrigir.**

  ```python
  # Antes
  spark = (SparkSession.builder.appName("...").config("spark.driver.memory", "8g")
           .config("spark.driver.port", "50001").config("spark.driver.host", "localhost")
           .getOrCreate())
  arquivos = glob.glob(os.path.join(str(BASE_CATEGORIZADA), "*.parquet"))
  df = spark.read.option("mergeSchema", "true").parquet(*arquivos)

  # Depois (Databricks e Databricks Connect)
  from pyspark.sql import SparkSession, functions as F
  spark = SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()
  CAT = dbutils.widgets.get("catalog")          # ou parâmetro do job / argparse no wheel
  df = spark.table(f"{CAT}.gold.base_woe")
  ```

- **No Databricks.** Configurações de memória, porta e host são ignoradas ou proibidas (em serverless, a maioria das `spark.conf` não pode ser alterada). `glob` não lista tabelas do UC; para arquivos, use caminhos de Volume (`/Volumes/...`) diretamente no `spark.read`.

#### ENG-31 — Relatório corporativo do terceiro versionado e publicado (alta · P)

- **Problema / evidência.** `docs/20241112_Report_terceiro_Modelo_ALTA_UTLZ_V6.xlsx` (20,7 MB; aba out.INFORMACOES com 7.274 Ndoc, 52.253 registros, safras fev/2023 a abr/2024) está no commit `5b4cecb`, publicado em `origin/main`. A visibilidade do repositório não foi verificada.
- **Como corrigir.** (1) Confirmar se há autorização para versionar e publicar. (2) Se não houver: remover do histórico com `git filter-repo --path docs/20241112_Report_terceiro_Modelo_ALTA_UTLZ_V6.xlsx --invert-paths` e fazer force-push coordenado (o repositório tem um único commit, o que simplifica). (3) Manter apenas um **template anonimizado** (nomes das abas e colunas, sem dados) como referência de formato para o TCC.
- **No Databricks.** Não carregar esse arquivo no workspace.

#### ENG-32 — Binários sem LFS e notebooks com saídas e caminhos pessoais (média · P)

- **Problema / evidência.** `.gitattributes:4-5` só marca xlsx/png como binários (sem LFS); perfis ~16,5 MB, crammer 3,27 MB, pearson 4,64 MB; 39 notebooks (5,28 MB) com saídas, 7 com erro, 15 com "Users/julia"; `organizar_dados.py:79` compara arquivos só pelo tamanho.
- **Como corrigir / no Databricks.** `nbstripout` no pre-commit; relatórios grandes gerados pelo Job e guardados como artefatos do MLflow ou em Volume, não no Git; manter no Git só as tabelas e figuras finais do TCC (pequenas). Notebooks Databricks no formato fonte (`.py` com `# Databricks notebook source`) versionam bem e não guardam saídas.

#### ENG-33 — Erros de unidade e de soma na planilha de inventário (média · P)

- **Problema / evidência.** `docs/20241008_Projeto_TGA.xlsx`, aba "02 - Processamento": tempos de 56 s e 57 s lançados como 56 e 57 minutos; mm:ss lido como decimal (7m27s → 7,27); total CSV de 331,95 min inflado (≈ 221 min correto; razão ~6,8×, não ~10×); tipos 281 + 154 + 53 = 488 ≠ 493; partições 30 vs 31.
- **Como corrigir / no Databricks.** Inventário gerado por código a partir das tabelas bronze (`information_schema.columns`, `count(*)` por tabela) e gravado em `tcc_credito.eda.inventario`. Se o TCC quiser comparar CSV e parquet, medir com `time.perf_counter()` numa task dedicada, em segundos, e registrar o tipo de cluster. Corrigir o texto do TCC que cite "~10×".

#### ENG-34 — README inconsistente e etapa 01 desacoplada (baixa · P)

- **Problema / evidência.** `README.md:21-22` afirma que nenhum script usa caminho absoluto (falso); `README.md:12` diz que a etapa 01 lê RAW_TRAIN, mas a Versão Final lê RAW_CSV_TRAIN, que `download_data.py:45-46` só extrai com `--csv`; `README.md:19` aponta BASE_MODELAGEM_TRATADA, que não tem produtor.
- **Como corrigir.** Reescrever o README a partir do DAG do Job novo: uma tabela "task → lê → grava → parâmetros", como pede o próprio formato atual do README, mas fiel ao código.

---

## 4. Data science

### 4.0 Desenho correto de validação (base de tudo)

A sequência abaixo resolve DS-01, DS-03, DS-04, DS-05 e parte de DS-06. **A ordem importa**: a partição é definida **antes** de qualquer etapa que olhe o target.

```
train_base (1.526.659 casos, 47.994 maus)
   │
   ├─(1) SPINE: 1 linha por case_id: case_id, date_decision, MONTH, WEEK_NUM, target
   │
   ├─(2) PARTIÇÃO (gravada em tabela, por hash, determinística)
   │       OOT  = período mais recente (temporal)
   │       DES / OOS = 70/30 por case_id dentro do período de desenvolvimento,
   │                   estratificado por MONTH × target
   │
   ├─(3) FEATURES point-in-time (só eventos com data < date_decision): não usam o target
   │
   ├─(4) Filtros não supervisionados (cobertura, variância, sentinelas): calculados em DES
   │
   ├─(5) Binning, WoE, IV, seleção, tuning: SÓ em DES
   │
   ├─(6) Ajuste final em DES; avaliação em OOS (overfitting) e OOT (estabilidade)
   │       métricas por MONTH e por WEEK_NUM; PSI/CSI DES × OOT
   │
   └─(7) Calibração para a safra-alvo e escala de score (faixas definidas em DES,
          validadas em OOS/OOT)
```

**Períodos sugeridos** (números de `reports/01_engenharia_dados/analise_safra.xlsx`):

| Desenho | Desenvolvimento (DES + OOS) | OOT | Comentário |
|---|---|---|---|
| **A (recomendado)** | 2019-01 a 2019-12: 1.070.762 casos, 33.048 maus (3,09%) | 2020-01 a 2020-10: 455.897 casos, 14.946 maus, reportado em dois blocos: 2020-01..03 (222.681; 4,41%) e 2020-04..10 (233.216; 2,19%) | Usa todas as safras; separa pré e pós-COVID no OOT; exige features point-in-time para todas as safras (resolve DS-06). |
| B | 2019-06 a 2020-01 | 2020-02 a 2020-03 | Próximo ao que já existe (fotos 201906–202003), mas com OOT pequeno e de alta inadimplência; ainda deixa 37,8% dos casos de fora. |
| C (estilo competição) | WEEK_NUM até um corte | últimas semanas | Útil como análise complementar da métrica de estabilidade. |

Cuidados com o desenho A:

- Safras pequenas no OOT: 2020-04 (8.289 casos, 179 maus) e 2020-10 (8.592, 189). Reporte intervalos de confiança (bootstrap ou DeLong) para Gini/AUC por safra.
- Fontes com cobertura dependente do período (por exemplo, `recorddate_4527225D` de tax_registry_a só existe de 2019-09 a 2020-10; `responsedate_4917613D` de static_cb só de 2020-03 a 2020-10) recriam o problema de DS-06 ("missing codifica a safra"). Meça a cobertura por MONTH antes de usar a variável (4.3) e prefira excluí-la, ou criar uma flag explícita, se a cobertura variar muito entre safras.
- Opcional: depois de fixar variáveis e hiperparâmetros em DES, reajustar em DES + OOS e manter o OOT intocado.

**Spine e partição (código):**

```python
from pyspark.sql import functions as F, Window

base = (spark.table(f"{CAT}.bronze.train_base")
        .select("case_id", F.to_date("date_decision").alias("date_decision"),
                "MONTH", "WEEK_NUM", "target"))
assert base.count() == base.select("case_id").distinct().count() == 1_526_659

w = Window.partitionBy("MONTH", "target").orderBy(F.xxhash64("case_id", F.lit("tcc-2025")))
spine = (base
         .withColumn("pos", F.percent_rank().over(w))                     # determinístico
         .withColumn("particao",
                     F.when(F.col("MONTH") >= 202001, "OOT")              # desenho A
                      .when(F.col("pos") < 0.70, "DES")
                      .otherwise("OOS"))
         .drop("pos"))
spine.write.mode("overwrite").saveAsTable(f"{CAT}.silver.spine")

# Conferência (vai para o TCC): volumetria e taxa de default por partição e safra
(spine.groupBy("particao", "MONTH")
      .agg(F.count("*").alias("casos"), F.sum("target").alias("maus"),
           F.avg("target").alias("taxa_maus"))
      .write.mode("overwrite").saveAsTable(f"{CAT}.relatorios.volumetria_particao"))
```

A janela por `(MONTH, target)` tem de 179 linhas (maus de 2020-04) a cerca de 122 mil (bons de 2019-12: 126.011 − 4.352 = 121.659) por partição, então o `percent_rank` é barato. O hash de `case_id` com uma constante dá o mesmo resultado em qualquer cluster (ENG-30).

### 4.1 Grão e vazamento

#### DS-01 — Grão errado: mais linhas que casos; mesmo cliente em treino e teste (crítica · M)

- **Problema.** A base de modelagem tem várias linhas por `case_id`, e o split é por linha.
- **Evidência.** AMOSTRA_ESTRATIFICADA tem 1.526.659 linhas; a base_join_7 tem **3.282.419** (`Versao_Final.ipynb` célula 23) e o binning registra **110.573 eventos** (`binning_result.txt:10`), mais que os **47.994** maus de toda a `train_base`. Os 949.097 casos de 201906–202003 aparecem em média ≈ 2,85 vezes e os maus ≈ 2,89 vezes; a taxa de evento sobe de 3,14% para 3,37%. A planilha registra "Base Modelagem" com 3.211.922 linhas e 109.052 maus (201909 = 527.830 linhas contra 98.706 casos). Mecanismos possíveis: `Data_referencia` de static_cb recalculada a partir de `month` (`20250402_Base_Final.py:203-205`); chave (case_id, Data_referencia) não única em applprev. `Criando_Base.py:433` descarta Data_referencia e o `randomSplit` é por linha (`Modelo_Logistico.py:370`).
- **Por que importa.** Cópias do mesmo cliente em treino e teste inflam AUC e KS (o KS de teste de 0,1783 não é independente); IV, binning e testes ficam ponderados por duplicatas, com peso maior para os maus.
- **Como corrigir.** Spine com 1 linha por `case_id` (4.0); features point-in-time (ENG-15) que retornam 1 linha por caso; `assert` de unicidade antes de gravar cada tabela (ENG-07); split por `case_id`.
- **No Databricks.** Restrição informativa `PRIMARY KEY (case_id)` nas tabelas silver/gold. Primeiro passo de diagnóstico na fase 0: carregar os checkpoints legados e medir `COUNT(*)`, `COUNT(DISTINCT case_id)` e `SUM(target)`, o que responde à dúvida 10 da seção 7 e entra no TCC como explicação do que mudou.

#### DS-02 — Vazamento temporal: features ancoradas no fim do mês (crítica · G)

- **Problema.** A coorte de cada foto é `date_decision > MES AND <= FOTO` com `'{FOTO}' AS Data_referencia` (FOTO = último dia do mês), e os registros auxiliares são filtrados pela própria data **até FOTO**, sem comparação com a `date_decision` do caso.
- **Evidência.** `20250309_Features_bureau_a1_VF.ipynb` célula 8 (`refreshdate_3813885D > MES AND <= FOTO`); `20250309_Features_tax_registry_VF.ipynb` célula 8 (`recorddate_4527225D >= MES AND <= FOTO`); `20250305_Features_APPLVET_AUT.ipynb` célula 6 (`creationdate_885D < data_ref`). Casos: `20250316_Left_Tabelas.ipynb` célula 9, case 2651214 (date_decision 2019-12-17) com `recorddate_4527225D_grupo_media6M/3M/1M = 180/90/30` → recorddate = 2019-12-31, **14 dias após a decisão**; `20250305_Features_TAX_REGISTRY.ipynb` célula 30, case 42349 (decisão 2020-01-03) com registro em 2020-01-17 ou depois. A feature `recorddate_4527225D_grupo_media3M` está na lista selecionada (`20250531_Variaveis_Selecionadas.txt:18`).
- **Por que importa.** Informação posterior à concessão entra nas features; as métricas ficam otimistas e o escore não pode ser reproduzido no momento da decisão.
- **Como corrigir.** Point-in-time por caso: `date_decision − N dias ≤ data_evento < date_decision` (código em ENG-15). Teste automatizado `max(data_evento) < date_decision` por tabela (ENG-07). Antes, medir `data_evento − date_decision` por tabela para documentar o tamanho do vazamento atual (dúvida 13 da seção 7).
- **No Databricks.** Opcional: **Feature Engineering in Unity Catalog** com tabelas de features de série temporal (`timeseries_columns`) e `FeatureLookup(..., timestamp_lookup_key="date_decision")`, que faz o join point-in-time automaticamente no `create_training_set`. Para o TCC, a agregação explícita de ENG-15 é mais simples e mais fácil de explicar; a Feature Store é um extra.

#### DS-03 — Binning, IV e seleção ajustados na base inteira antes do split (alta · M)

- **Problema / evidência.** `20250517_Tratamento_Categorizacao.py:1041-1051` ajusta o OptimalBinning com o target na BASE_CATEGORIZADA inteira (Totals 3.282.419 em todos os blocos); Cramér, Pearson e regressões (`Importancia_var_Numericas.py:357, 627-629`) também usam DES + OOS; o corte de nulos (≥ 90%) é calculado na base inteira; o split só ocorre na etapa 09.
- **Por que importa.** Os cortes, o WoE e o IV que orientam a seleção viram o target das linhas que depois viram teste. Com no máximo 3 bins numéricos por variável em milhões de linhas, o otimismo numérico tende a ser pequeno; o problema é metodológico, e qualquer banca de Estatística vai apontá-lo.
- **Como corrigir / no Databricks.** Tudo o que é supervisionado roda com `.where("particao = 'DES'")` (4.0, passo 5). As regras ajustadas (cortes, WoE, lista de variáveis) são artefatos da run do MLflow e só são **aplicadas** a OOS e OOT.

#### DS-33 — target e chaves nas tabelas de features; falta flag de presença (baixa · P)

- **Problema / evidência.** `SELECT A.* FROM tabela_base A` leva case_id, date_decision, month, week_num, target e Data_referencia para todo arquivo de features (célula 30 dos personalizados; consultas finais dos VF); não há contagem de registros nem flag de ausência.
- **Como corrigir / no Databricks.** Tabelas de features só com `case_id` + features; o target fica só na spine (ou numa tabela de rótulos unida no treino, padrão do `FeatureLookup`). Toda fonte ganha `<fonte>_qtd_total` e `<fonte>_qtd_<n>d` (ENG-15), que separam "sem histórico" (contagem 0) de "valor nulo".

### 4.2 Desenho amostral, validação e métricas

#### DS-04 — Sem validação out-of-time nem análise de estabilidade (crítica · M)

- **Problema / evidência.** A etapa 02 divide aleatoriamente dentro de cada MONTH (sem OOT); a etapa 09 usa `randomSplit([0.7, 0.3], seed=123)` (`Modelo_Logistico.py:370`); a planilha previa OOT a partir de 2020-04 (aba "05 - Plano Amostral"); não há PSI/CSI, IV/Gini por safra ou por WEEK_NUM em nenhum script. A taxa de maus vai de 2,60% (2019-01) a 4,68% (2020-02) e 1,96% (2020-08).
- **Por que importa.** A competição avalia exatamente a **estabilidade** do Gini ao longo de WEEK_NUM. Sem OOT, o TCC não responde à pergunta da própria base.
- **Como corrigir.** Desenho A de 4.0 + avaliação por safra e semana (4.6, "Avaliação") + métrica de estabilidade da competição e PSI/CSI (4.6, "Estabilidade").

#### DS-05 — DES/OOS da etapa 02 descartado; randomSplit por linha (alta · P)

- **Problema / evidência.** `tipo_amostra` chega à base_join_7 e à BASE_CATEGORIZADA, mas `Criando_Base.py:178, 433` a descarta; nenhum script filtra por ela; a etapa 09 refaz três `randomSplit` (`Modelo_Logistico.py:370`, `Modelo_XGBoost.py:411`, `ajustado2_trat.py:694`). A estratificação da etapa 02 é só por MONTH, não por target.
- **Como corrigir / no Databricks.** A coluna `particao` vive na spine (`tcc_credito.silver.spine`) e é propagada por join até a base de modelagem; todas as etapas supervisionadas filtram por ela; a volumetria e a taxa de default por partição e safra vão para o TCC (tabela `volumetria_particao` em 4.0).

#### DS-26 — Métricas de validação insuficientes e desempenho baixo (média · M)

- **Problema / evidência.** Só AUC e KS impressos (`Modelo_Logistico.py:503-519`); a ROC versionada é de **treino** (AUC 0,624) e o KS é de **teste** (0,1783), amostras diferentes; AUC de teste não persistida; sem Gini, Brier, calibração, tabela de decis, PSI ou métricas por safra. A ROC tem trechos retos (FPR 0,25 → 0,29 e 0,61 → 0,86) por empates de score; o KS é acumulado linha a linha dentro de blocos de score empatado (Window por linha, l.212-220).
- **Como corrigir.** Uma função única de avaliação, aplicada a DES, OOS e OOT e por MONTH/WEEK_NUM (4.6, "Avaliação").

#### DS-29 — Tuning de hiperparâmetros não realizado (média · P)

- **Problema / evidência.** `Modelo_Logistico.py:450-474` define grade e CrossValidator, l.481 comentado, l.489 fit direto, l.514-515 imprime "Melhor Parâmetro … encontrado" para o valor fixo 0,001; `ajustado2_trat.py:755-778` define 216 × 5 sem usar.
- **Como corrigir / no Databricks.** Para a logística WoE com 10–25 variáveis, regularização costuma ser desnecessária; declare isso. Para o XGBoost, busca com **Optuna** (ou Hyperopt) em DES, validação cruzada estratificada por `case_id` (uma linha por caso) ou por blocos de MONTH, com cada trial registrado como run aninhada no MLflow (`mlflow.xgboost.autolog()`). Nunca imprimir "melhor parâmetro" sem busca.

### 4.3 Construção de features

#### DS-06 — 37,8% dos casos sem features; Missing codifica a safra (alta · M)

- **Problema / evidência.** As fotos cobrem só 2019-06-30 a 2020-03-31, mas `20250402_Base_Final.py:250-251` faz left join a partir de toda a amostra (MONTH 201901–202010). São **577.562 casos (37,83%)** sem nenhuma feature, com taxa de maus de 2,58%, contra 3,49% dentro das fotos. 227 das 234 variáveis binadas têm ≥ 50% de nulos. static_cb e tax_registry têm 0 linhas em 2019-06/07/08.
- **Por que importa.** Parte do IV e dos coeficientes de "Missing" mede o **período** da decisão, não o cliente; ajuda a explicar o IV máximo de 0,0956 e a AUC de 0,624.
- **Como corrigir.** Features point-in-time para todas as safras (DS-02). Para cada variável candidata, medir em DES a cobertura e a taxa de evento por MONTH; descartar ou sinalizar as de cobertura instável:

  ```python
  cobertura = (base.where("particao = 'DES'")
               .groupBy("MONTH")
               .agg(*[F.avg(F.col(c).isNotNull().cast("int")).alias(c) for c in candidatas]))
  # unpivot -> (MONTH, variavel, cobertura) -> tabela relatorios.cobertura_safra
  ```

#### DS-12 — Features num_letras (comprimento de string de código) (alta · P)

- **Problema / evidência.** `num_letras_<var> = F.length(var)` e `Max/Min_num_letras_*`. Valores mascarados ("a55475b1") têm sempre 8 caracteres; códigos "P94_109_143" de 9 a 12. A variável de maior IV, `Max_num_letras_rejectreason_755M_6_0M` (0,0956), tem corte em 9,50, que separa o hash de 8 letras dos códigos "P…" (`binning_result.txt:6347-6356`); 55 das 234 binadas são num_letras.
- **Por que importa.** O "poder preditivo" vem de codificação acidental ou da simples presença de registro; difícil de defender num TCC de Estatística.
- **Como corrigir.** Remover num_letras. Usar a própria categoria (binning categórico em DES, categorias raras agrupadas, "a55475b1" tratado como ausência/código especial, DS-22) e as contagens de registros por fonte.

#### DS-13 — Features de data com âncora e sinal inconsistentes (alta · P)

- **Problema / evidência.** Três convenções: `datediff(MES, data)` (`bureau_b2_VF` célula 6), `datediff(data, MES)` em tax_registry (sinal invertido) e `datediff(FOTO, data)` em statics/statics_cb VF. A coluna usada como filtro da população vira feature e fica limitada por construção (`diff_lastapplicationdate_877D` ∈ [0, 30/90/180]; `recorddate_4527225D_grupo_media6M/3M/1M = 180/90/30`). Médias de datas futuras e passadas misturadas (`dias_desde_dateofcredend_289D = −748,5`).
- **Como corrigir.** Convenção única: `dias_desde = datediff(date_decision, data_evento)` para eventos passados (recência: mínimo de dias desde) e `dias_ate = datediff(data_vencimento, date_decision)` para vencimentos futuros; nada de somar ou tirar média de datas; nenhuma feature derivada da coluna que define a população; descartar variância zero em DES.

  ```python
  # Depth 0 (static_0, static_cb_0): atributos na data da decisão, sem janela
  static = (spark.table(f"{CAT}.bronze.static_0").join(spine, "case_id")
            .select("case_id",
                    F.datediff("date_decision", F.to_date("lastapplicationdate_877D"))
                     .alias("static_dias_desde_ultimo_pedido"),
                    F.datediff("date_decision", F.to_date("lastrejectdate_50D"))
                     .alias("static_dias_desde_ultima_recusa")))
  ```

  (Antes de usar, verifique se essas datas podem ser posteriores à decisão; se forem, trate como vazamento ou como nulo.)

#### DS-14 — População definida pela própria coluna de data; histórico truncado (alta · M)

- **Problema / evidência.** person filtrada por `empl_employedfrom_271D` ("Start date of employment") → 96 de 2.973.991 linhas no protótipo; static por `lastapplicationdate_877D`; bureau_a1 por `refreshdate_3813885D`. Histórico truncado por índice (`num_group1 <= 4` ou `<= 10`), não pelos k mais recentes. Cobertura máxima na coorte 1M: person ≤ 0,16%, bureau_b1 ≤ 4,2%.
- **Como corrigir.** Depth 0 e o requerente de person_1 **sem janela** (atributos na decisão); depth 1/2 com todo o histórico anterior à `date_decision`, mais recortes de 30/90/180/365 dias; se for preciso limitar, `row_number()` por data do evento, não por `num_group1`. Documentar, por tabela, qual coluna é o timestamp do evento (uma linha por tabela no contrato de features).

#### DS-15 — INNER JOINs encadeados eliminam casos (alta · P)

- **Problema / evidência.** `pipeline_completo`, `pipeline_categorical` e `extract_features_multiple` unem variáveis com `how="inner"` e filtram `valor isNotNull` (`bureau_b2_VF` célula 6); por fim `INNER JOIN` com a tabela base nos VF. Em BUREAU_a1_AUT célula 10 sobreviveram 58.889 de 60.726 casos.
- **Como corrigir.** Um único `groupBy(case_id).agg(...)` sobre a tabela longa e LEFT JOIN a partir da spine (ENG-15); teste de que a contagem final é igual à da spine.

#### DS-16 — Pivot com first() descarta registros (alta · M)

- **Problema / evidência.** tax_registry: `pivot_values=[1..10]` exclui `num_group1 = 0` (`tax_registry_VF` célula 8; o grupo 0 existe, case 2677704 com amount 245,0); bureau_b2: `first` mantém 1 de até 5 pagamentos por contrato; applprev: pivot por `num_group1` transforma "média das aplicações anteriores" no valor de **uma** aplicação (as 72 numéricas de applprev selecionadas são todas do grupo 0).
- **Como corrigir.** Agregar direto da tabela longa; depth 2 em dois níveis (por contrato e depois por caso):

  ```python
  # credit_bureau_a_2 (188.298.452 linhas): DPD por pagamento -> por contrato -> por caso
  # Segundo docs/feature_definitions.csv, há dois conjuntos de colunas:
  #   contratos encerrados: pmts_year_507T + pmts_month_158T + pmts_dpd_303P
  #   contratos ativos:     pmts_year_1139T + pmts_month_706T + pmts_dpd_1073P
  # Exemplo com os encerrados; os ativos seguem o mesmo padrão com as outras três colunas.
  a2 = spark.table(f"{CAT}.bronze.credit_bureau_a_2")
  a2 = a2.withColumn("dt_pag", F.make_date(F.col("pmts_year_507T").cast("int"),
                                           F.col("pmts_month_158T").cast("int"), F.lit(1)))
  por_contrato = (a2.join(spine.select("case_id", "date_decision"), "case_id")
                    .where("dt_pag < date_decision")
                    .groupBy("case_id", "num_group1")
                    .agg(F.max("pmts_dpd_303P").alias("dpd_max"),
                         F.sum((F.col("pmts_dpd_303P") > 0).cast("int")).alias("n_meses_atraso"),
                         F.max_by("pmts_dpd_303P", "dt_pag").alias("dpd_ultimo")))
  bureau_a2 = (por_contrato.groupBy("case_id")
               .agg(F.count("*").alias("bureau_a2_qtd_contratos"),
                    F.max("dpd_max").alias("bureau_a2_dpd_max"),
                    F.sum((F.col("dpd_max") > 30).cast("int")).alias("bureau_a2_qtd_contr_dpd30"),
                    F.max("dpd_ultimo").alias("bureau_a2_dpd_ultimo_max")))
  ```

  Pelo dicionário oficial, `pmts_dpd_1073P` é o DPD de contratos **ativos** e `pmts_dpd_303P` o de contratos **encerrados**. Não misture o ano de um conjunto com o mês do outro (por exemplo, `pmts_year_1139T`, que é de contrato ativo, com `pmts_month_158T`, que é de contrato encerrado). Gere features separadas para ativos e encerrados e confira os nomes em português contra o dicionário (as renomeações da etapa 01 estão erradas, ver DS-36). O próprio dicionário descreve `num_group1` de forma trocada em `pmts_month_706T` e `pmts_month_158T`, então valide numa amostra que ano e mês do mesmo conjunto vêm preenchidos juntos.

#### DS-17 — Features não determinísticas (first, modo) (média · P)

- **Problema / evidência.** `F.first(col)` sem ordenação após groupBy (bureau_b1 e pivots); modo por `rank` com `F.first` no desempate; `F.expr('mode(...)')` no APPLVET_AUT. Variáveis afetadas no modelo: `Categoria_mais_frequente_status_219L_6_0M_ohe_R` (+4,98), `education_88M1M_ohe_c8e1a1d0` (−3,46).
- **Como corrigir.** Regra explícita: "mais recente" com `F.max_by(col, F.struct(data, num_group1))`; modo com desempate determinístico (maior contagem, depois ordem alfabética):

  ```python
  w = Window.partitionBy("case_id").orderBy(F.desc("n"), F.asc("categoria"))
  modo = (eventos.groupBy("case_id", F.col("status_219L").alias("categoria")).agg(F.count("*").alias("n"))
                 .withColumn("r", F.row_number().over(w)).where("r = 1")
                 .select("case_id", F.col("categoria").alias("applprev_status_modo")))
  ```

#### DS-18 — Fontes perdidas (bureau_a1, person, b1/b2, deposit, a_2 etc.) (alta · G)

- **Problema / evidência.** `20250402_Base_Final.py` não lê bureau_a1; person se perde pelo bug do join 4 (ENG-03); bureau_b1/b2 chegam à base_join_7 mas somem no corte de ≥ 90% de nulos; `deposit_1` nunca é processado (DEPOSIT é cópia do APPLPREV); credit_bureau_a_2 excluída por "não possuir variável data", embora tenha `pmts_year_1139T`, `pmts_month_158T`, `pmts_month_706T`; debitcard excluída por datas 2001–2017 (data de abertura, naturalmente histórica). O modelo final usa só applprev, static, static_cb e tax_registry.
- **Por que importa.** Bureau costuma ser a fonte mais preditiva em risco de crédito; ficou fora sem registro do motivo.
- **Como corrigir.** Uma tabela silver de features por fonte (seção 5.2), inclusive `credit_bureau_a_1/a_2`, `credit_bureau_b_1/b_2`, `person_1` (requerente) e `person_2`, `deposit_1`, `debitcard_1`, `other_1`, `applprev_2`. Medir cobertura e IV de cada fonte em DES antes de excluir e registrar o motivo de cada exclusão numa tabela (`relatorios.funil_fontes`).

#### DS-31 — Valores sentinela e regra de outlier IQR indiscriminada (média · P)

- **Problema / evidência.** Regra 1,5·IQR aplicada até ao target (`qtd_outlier_sup = 47.994`); sentinelas: `dateofcredend_353D`/`dateofrealrepmt_138D` de 1900-01 a 2098-01; `dpdmax_757P` e `pmts_dpd_303P` com mínimo −30; `collater_valueofguarantee_1124L/876L` com máximo 98.780.000.000; `amount_416A` com mínimo −40.000.
- **Como corrigir.** Na silver, converter sentinelas em nulo com flag (datas < 1950 ou > 2050 em colunas de evento; DPD negativo; datas de evento ≥ `date_decision`); winsorização p1/p99 ajustada em DES quando a variável for usada em escala bruta (para binning não é necessária). Lembrar que vencimentos futuros (`dateofcredend_289D` após 2020-10) são legítimos: viram `dias_ate`, não outlier.

#### DS-32 — Janelas desalinhadas dos meses e limites inconsistentes (média · P)

- **Problema / evidência.** `MES = FOTO − timedelta(30/90/180)` com coorte `date_decision > MES`; covariáveis ora `> MES`, ora `>= MES`; decisões do dia 1 de vários meses ficam fora de todas as janelas 1M (201907: 93.960 de 97.566; 202003: 60.726 de 60.748).
- **Como corrigir.** Janelas semiabertas relativas à decisão (`date_decision − N ≤ data_evento < date_decision`), numa única função testada (ENG-15).

#### DS-34 — person_1 mistura pessoas; persontype tratado como número (média · P)

- **Problema / evidência.** `20250305_Features_PERSON.ipynb` célula 12 (`num_group1 <= 4`) e célula 16 (média de `birth_259D` por case_id) misturam requerente (`num_group1 = 0`) com contatos e parentes; `persontype_1072L` movida para numéricas com média, soma e range.
- **Como corrigir.** Atributos do requerente com `num_group1 = 0` (idade na decisão, ocupação, estado civil…); para as demais pessoas, só contagens por tipo (`persontype_1072L` como categórica).

### 4.4 Binning, seleção e redundância

#### DS-07 — monotonic_trend='ascending' colapsa 167/234 variáveis (crítica · P)

- **Problema / evidência.** `20250517_Tratamento_Categorizacao.py:258-265`: `OptimalBinning(min_n_bins=2, max_n_bins=10, dtype='numerical', monotonic_trend='ascending', solver='cp')` para todas as variáveis, sem registrar `optb.status`. Em `binning_result.txt`, **167** variáveis ficam só com `(-inf, inf)` + Missing ("Monotonic trend undefined"); 113 delas têm IV ≥ 0,02 vindo **só do Missing**. Exemplo: `diff_dateofbirth_337D1M` (idade) tem R² 0,02 nos não missing (`metricas_regressao.txt:114`) mas bin único com IV 0,0022 (`binning_result.txt:2753-2758`).
- **Por que importa.** Toda relação decrescente ou não monotônica vira indicador de missing; o ranking de IV mede presença da fonte, não o valor da variável; explica empates de score e V de Cramér altos entre famílias distintas.
- **Como corrigir.**

  ```python
  # Antes
  OptimalBinning(name=c, min_n_bins=2, max_n_bins=10, dtype="numerical",
                 monotonic_trend="ascending", solver="cp")

  # Depois (ajustado só em DES; status registrado)
  optb = OptimalBinning(name=c, dtype="numerical", solver="cp",
                        monotonic_trend="auto_asc_desc",      # ou "peak"/"valley" com justificativa
                        max_n_bins=8, min_bin_size=0.05,
                        max_pvalue=0.05, max_pvalue_policy="consecutive")
  optb.fit(x_des, y_des)
  registro = {"variavel": c, "status": optb.status, "n_bins": len(optb.splits) + 1,
              "iv": float(optb.binning_table.build().loc["Totals", "IV"])}
  ```

  Além disso: remover constantes antes do binning; reportar o IV **com e sem** o bin Missing (IV dos não missing = poder do valor; IV do Missing = poder da presença), e criar flags explícitas de presença por fonte em vez de deixar o Missing carregar esse sinal.

#### DS-35 — WoE não materializado e parâmetros de binning implícitos (média · P)

- **Problema / evidência.** `optb.transform(x, metric='woe')` só em funções não usadas (`Tratamento_Categorizacao.py:177, 198`); a aplicação grava rótulos string (l.659, 662); sem `min_bin_size`, `min_prebin_size`, `max_pvalue`, `special_codes`; bin Special com Count 0 em todas as tabelas; 6 de 67 variáveis com ≥ 2 bins têm bins adjacentes com p > 0,05 (ex.: `amount_4527230A_minimo1M`, p = 0,422912).
- **Como corrigir / no Databricks.** Gerar `<var>_woe` a partir dos splits ajustados em DES (ENG-21); parâmetros explícitos e registrados no MLflow (`mlflow.log_params`); documentar a convenção de sinal. No optbinning, o WoE de um bin com taxa de evento acima da média é **negativo** (ex.: `[9,50, inf)` de `Max_num_letras_rejectreason_755M_6_0M` com ER 0,067046 e WoE −0,723409, `binning_result.txt:6347-6383`). Portanto, numa logística sobre WoE, os coeficientes devem ser todos **negativos**; um coeficiente positivo sinaliza colinearidade e deve tirar a variável do modelo.

#### DS-09 — Seleção não aplicada e sem critérios documentados (crítica · M)

- **Problema / evidência.** Nenhum código lê `reports/07_selecao_covariaveis/20250531_Variaveis_Selecionadas.txt`; `Criando_Base.py:433` exporta todas as colunas string; o modelo tem 260 variáveis-base e 687 dummies, contra 268 nomes na lista (266 coincidem com as 270 do dicionário do modelo). A lista curta de 23 tem 9 variáveis com IV < 0,02, 82 pares com V ≥ 0,5 (máx. 0,9653) e 2 constantes. Variáveis constantes (26) entram no modelo.
- **Por que importa.** O texto do TCC descreveria uma seleção que não ocorreu; o modelo carrega constantes e cópias (multicolinearidade, coeficientes instáveis).
- **Como corrigir.** **Funil codificado**, calculado em DES, com contagem de variáveis por etapa (vira uma tabela do TCC):

  | Etapa | Critério sugerido | Registro |
  |---|---|---|
  | 1. Qualidade | cobertura mínima (ex.: ≥ 5% de não nulos em DES); não constante; cobertura estável entre safras de DES | `funil_selecao` |
  | 2. Poder univariado | IV ≥ 0,02 (com binning `auto_asc_desc` em DES) e status do binning "OPTIMAL" | idem |
  | 3. Estabilidade | PSI DES × OOS < 0,10 e sinal da tendência do WoE estável entre safras de DES (IV por safra) | idem |
  | 4. Redundância | em pares com \|r\| entre WoE > 0,7 (ou V > 0,7), manter a de maior IV | `associacoes` |
  | 5. Multivariada | stepwise por AIC/BIC na logística WoE (ou L1 com CV), VIF < 5, todos os coeficientes negativos (convenção do WoE) | coeficientes + VIF |

  Os limiares acima são usuais na literatura de scorecards; escolha e justifique os seus no texto. A lista final é um artefato da run (`mlflow.log_dict`) e uma tabela Delta, **lida** pelas etapas seguintes.

```python
funil = []
def registrar(etapa, variaveis):
    funil.append({"etapa": etapa, "n": len(variaveis), "variaveis": sorted(variaveis)})
    return variaveis

v = registrar("candidatas", candidatas)
v = registrar("qualidade", [c for c in v if cob[c] >= 0.05 and not constante[c]])
v = registrar("iv>=0.02", [c for c in v if iv[c] >= 0.02 and status[c] == "OPTIMAL"])
v = registrar("psi<0.10", [c for c in v if psi_des_oos[c] < 0.10])
v = registrar("redundancia", remover_redundantes(v, corr_woe, iv, limiar=0.7))
v = registrar("stepwise", stepwise_bic(X_des[v], y_des))
mlflow.log_dict({"funil": funil}, "funil_selecao.json")
```

#### DS-08 — Correlação de Pearson enviesada (crítica no método · P)

- **Problema / evidência.** `20250528_Correlacao_Pearson.py:340-343` (médias por coluna sobre os próprios não nulos), 353-356 (`stddev_pop` por coluna), 378-383 (numerador só nas linhas com os dois valores), **402 (`n = dataframe.count()`, todas as linhas)** e 408-410. Resultado: `amount_4527230A_maximo6M|amount_4527230A_maximo3M = 0,2844` (`pearson_v2_analysis.txt:44171`), exatamente 1 − 0,715579 (fração de missing); máximo |r| = 0,4179; só 1 par acima de 0,3.
- **Como corrigir.**

  ```python
  # r de Pearson nas linhas completas do par (somas suficientes numa agregação)
  def pearson_par(df, x, y):
      d = df.where(F.col(x).isNotNull() & F.col(y).isNotNull())
      s = d.agg(F.count("*").alias("n"), F.sum(x).alias("sx"), F.sum(y).alias("sy"),
                F.sum(F.col(x) * F.col(x)).alias("sxx"), F.sum(F.col(y) * F.col(y)).alias("syy"),
                F.sum(F.col(x) * F.col(y)).alias("sxy")).first()
      num = s.n * s.sxy - s.sx * s.sy
      den = ((s.n * s.sxx - s.sx ** 2) * (s.n * s.syy - s.sy ** 2)) ** 0.5
      return (num / den if den else None), s.n
  # Ou, na prática: F.corr(x, y) já ignora pares com nulo, e Correlation.corr para muitos pares.
  ```

  Para a seleção, a medida certa é a correlação entre os **WoE** em DES (DS-25), calculada de uma vez com `Correlation.corr` (ENG-19).

#### DS-11 — Multicolinearidade e redundância massivas (alta · M)

- **Problema / evidência.** Janelas 1M ⊂ 3M ⊂ 6M com o mesmo limite superior geram valores idênticos; o pivot do APPLVET_AUT faz `0_Primeiro_Valor = 0_Media__ = 0_Minimo = 0_Maximo = 0_Soma` (no modelo, as cinco versões de `mainoccupationinc_437A_6_0M` com coeficiente −0,03, `coeficientes_modelo.csv` l.155-159); static/static_cb (depth 0) replicados nas 3 janelas com sinais opostos (`education_88M1M` −3,46, `education_88M3M` +0,30, `education_88M6M` −0,30); 197/234 variáveis com IV idêntico a outra; 2.022 pares com V ≥ 0,9.
- **Como corrigir.** Depth 0 uma única vez, sem janela; para depth 1/2, poucas agregações não redundantes (contagem, máximo, média, último valor, recência); remover cópias exatas (hash da coluna ou correlação = 1) e `range`; VIF e correlação entre WoE no funil (DS-09).

  ```python
  # Detectar cópias exatas entre colunas candidatas (em DES)
  hashes = des.agg(*[F.sum(F.xxhash64(F.coalesce(F.col(c).cast("string"), F.lit("∅")),
                                      F.col("case_id"))).alias(c) for c in candidatas]).first()
  grupos = {}
  for c in candidatas:
      grupos.setdefault(hashes[c], []).append(c)
  copias = [g for g in grupos.values() if len(g) > 1]
  ```

#### DS-22 — Categóricas sem tratamento; coeficientes extremos em categorias raras (alta · M)

- **Problema / evidência.** O binning só cobre numéricas (`Tratamento_Categorizacao.py:1048`); 26 categóricas entram com one-hot sem frequência mínima (`Modelo_Logistico.py:390-394`); com `standardization=True` o L2 penaliza menos dummies raras. Coeficientes: +4,98 (`status_219L_6_0M = R`), −3,46 (`education_88M1M = c8e1a1d0`), −2,39 (`postype_4733339M_6_0M = P140_48_169`). O código mascarado "a55475b1" entra como categoria.
- **Como corrigir.** `OptimalBinning(dtype="categorical", cat_cutoff=0.01 a 0.05, min_bin_size=0.05)` ajustado em DES (agrupa categorias raras e ordena pela taxa de evento); "a55475b1" e equivalentes em `special_codes` ou convertidos em nulo; tabela com n e taxa de default por categoria (anexo do TCC).

#### DS-23 — Importância medida por regressão linear em amostra subamostrada (alta · P)

- **Problema / evidência.** `Importancia_var_Numericas.py:627-629` (todos os target = 1 + 5% dos target = 0, ≈ 41% de evento), l.300 (`na.drop()` por variável), l.310-319 (LinearRegression, R²/MSE na própria amostra), l.326 (2 casas). Resultado: 158 de 234 com R² "0.00"/"-0.00".
- **Como corrigir.** Substituir por IV, Gini/AUC e KS univariados em DES (incluindo o bin Missing), conferidos em OOS; ou logística univariada sobre o WoE. Todos já saem do `BinningProcess.summary()` (IV, Gini, status por variável). Precisão completa em tabela Delta.

#### DS-24 — V de Cramér sem correção de viés e com nulos inconsistentes (média · P)

- **Problema / evidência.** V = sqrt(chi²/n / min(k−1, r−1)) sem correção (`Cramer_IV.py:284-296`); maiores V entre `name_4527232M_modo*` (alta cardinalidade, 0,9996); o groupBy cria grupo nulo, os equi-joins o descartam do chi², mas `grand_total` e `distinct().count()` o incluem.
- **Como corrigir.** V corrigido de Bergsma (ou U de Theil), com k e r reportados; nulos rotulados como "Missing" antes da contingência (`fillna("Missing")` ou `eqNullSafe`); contingências em lote (ENG-19).

#### DS-25 — Redundância medida na escala bruta, não na representação modelada (média · P)

- **Problema / evidência.** `pearson_v2_analysis.txt` e `metricas_regressao.txt` usam as 234 numéricas brutas; o modelo usa só as `*_binned`.
- **Como corrigir.** Redundância na representação que entra no modelo: correlação entre WoE em DES (com `Correlation.corr`). Spearman na escala bruta só como análise descritiva.

#### DS-19 — percentile_approx com accuracy 8 invalida os perfis (média · P)

- **Problema / evidência.** `gerar_perfil_excel` chama `perfil_colunas_numericas(..., precision=8)` (`Versao_Final.ipynb` e `_arquivo/…_copia_raiz.ipynb` célula 6). Nos 18 xlsx, 677 de 677 numéricas têm Perc_5 = Perc_10 = Mínimo e Perc_90 = Perc_95 = Máximo; o target aparece com Perc_95 = 1 (o verdadeiro é 0).
- **Como corrigir.** `accuracy = 10000` (padrão do Spark) ou maior; validar contra quantis exatos numa amostra; `dbutils.data.summarize(df, precise=True)`. Refazer os perfis citados no TCC.

#### DS-20 — Critério "Variável Eleita" frágil (média · P)

- **Problema / evidência.** No DataFrame, variabilidade = desvio/média > 0,1 (falha com média ≤ 0) e Eleita = variabilidade E %nulos ≤ 5; no Excel, variabilidade = p5 ≠ p95 (≡ mín ≠ máx, por DS-19). case_id "Eleita" em todas as tabelas; base.xlsx elege 4/4 (case_id, MONTH, WEEK_NUM, target); static 0/83.
- **Como corrigir.** Excluir IDs, chaves, target, MONTH e WEEK_NUM dos perfis; corte de nulos alto (> 95–99%) com bin Missing; quase constância pela frequência da moda (ex.: > 99%); cobertura medida no nível case_id, depois do join, e por safra. Seleção supervisionada só em DES (funil de DS-09).

#### DS-21 — IV/WoE da etapa 01 mal implementado (alta, fora do pipeline principal · P)

- **Problema / evidência.** `20250122_Information_Value_WOE.ipynb` célula 6: `valor_bom=1`, `valor_mau=0` (WoE com sinal trocado; o IV não muda); `woe = ln(pct_bons/pct_maus)` sem suavização; as 38 variáveis da base externa inferidas como string, e o ramo de decis nunca roda; "IV Auxiliar" = pct_bons − pct_maus.
- **Como corrigir.** Não usar esses IV no TCC. Toda medida de IV/WoE passa a vir do `BinningProcess` (DES), com evento = target 1 explícito e suavização para células zero quando calculada à mão:

  ```python
  # IV manual (conferência) com suavização de 0,5
  t = (des.groupBy("bin").agg(F.sum("target").alias("maus"),
                              F.sum(1 - F.col("target")).alias("bons")))
  tot = t.agg(F.sum("maus").alias("M"), F.sum("bons").alias("B")).first()
  iv = (t.withColumn("pm", (F.col("maus") + 0.5) / (tot.M + 0.5))
          .withColumn("pb", (F.col("bons") + 0.5) / (tot.B + 0.5))
          .agg(F.sum((F.col("pb") - F.col("pm")) * F.log(F.col("pb") / F.col("pm")))).first()[0])
  ```

#### DS-37 — Filtros dos scripts de referência descartam variáveis úteis (baixa · P)

- **Problema / evidência.** `pipeline/_referencias/scripts_renato/rotinas_engenharia.py:68-70` descarta colunas com distinct/count < 0,01 (elimina qualquer binária em 1,5 milhão de linhas); `Model.py:232` fixa `monotonic_trend='ascending'` (o mesmo padrão reapareceu em DS-07).
- **Como corrigir.** Usar só como inspiração; os critérios do funil de DS-09 substituem esses filtros.

### 4.5 Modelagem

#### DS-10 — Armadilha das dummies (keep + dropLast) (alta · P)

- **Problema / evidência.** `Modelo_Logistico.py:389-401`: `StringIndexer(handleInvalid='keep')` cria um índice extra para inválidos e `OneHotEncoder(dropLast=True)` descarta justamente esse índice, então todas as categorias reais permanecem, colineares com o intercepto; o ajuste só converge pelo L2 (`regParam=0.001`), que divide o efeito simetricamente: `diff_assignmentdate_4527235D6M_binned_ohe_Missing = 0,31` e `_ohe_(-inf, inf) = −0,31` (`coeficientes_modelo.csv` l.40-41).
- **Por que importa.** Coeficientes não identificáveis sem a penalização; a coluna "Efeito" (Aumenta/Diminui Risco) não tem leitura absoluta; não há erros-padrão nem p-valores.
- **Como corrigir.** Logística sobre **WoE** (um coeficiente por variável, formato scorecard) e, para inferência, ajuste sem penalização com erros-padrão:

  ```python
  import statsmodels.api as sm

  X = sm.add_constant(pdf_des[[f"{v}_woe" for v in vars_finais]])
  glm = sm.GLM(pdf_des["target"], X, family=sm.families.Binomial()).fit()
  tabela = glm.summary2().tables[1]        # coef., erro-padrão, z, p-valor, IC95%
  mlflow.log_table(tabela.reset_index(), "coeficientes_glm.json")
  ```

  Com ~750 mil linhas em DES e 10–25 variáveis WoE, o `statsmodels` roda no driver sem dificuldade. Se for manter dummies, use categoria de referência explícita (`handleInvalid="error"` ou `"skip"` + `dropLast=True`).

#### DS-28 — XGBoost: treino na base inteira, índices ordinais, skip de nulos (alta · M)

- **Problema / evidência.** `ajustado2_trat.py:784` `pipeline.fit(dados_Trat)` (base inteira, incluindo o teste); `20250608_Modelo_XGBoost.py:420-432` usa só os índices do StringIndexer (ordem de frequência) e nenhuma numérica; `ajustado2_trat.py:721-725` `VectorAssembler(handleInvalid='skip')` descarta qualquer linha com nulo; `scale_pos_weight = neg/pos` distorce probabilidades.
- **Como corrigir.** Mesmo split, mesmas features de entrada (numéricas originais com nulo nativo + categóricas codificadas em DES) e mesma função de avaliação da logística.

  ```python
  import xgboost as xgb, mlflow
  mlflow.xgboost.autolog()

  clf = xgb.XGBClassifier(
      n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
      min_child_weight=50, reg_lambda=1.0, eval_metric="auc", early_stopping_rounds=100,
      tree_method="hist", enable_categorical=True, missing=float("nan"))
  clf.fit(X_des, y_des, eval_set=[(X_oos, y_oos)])        # OOT nunca entra no ajuste
  ```

  Com ~750 mil linhas em DES, um XGBoost de nó único (`hist`) é suficiente; `xgboost.spark.SparkXGBClassifier` (`num_workers`, `missing=np.nan`) só se o volume crescer muito. Sem `scale_pos_weight` (ou, se usado, recalibrar as probabilidades depois). Opcional: `monotone_constraints` coerentes com a direção do WoE, para o desafiante ser interpretável.

#### DS-30 — Modelo documentado na planilha difere e trata índice como numérico (alta · P)

- **Problema / evidência.** `docs/20241008_Projeto_TGA.xlsx` aba "11 - Modelo Logístico": Ridge com 260 e Lasso com 34 variáveis `*_binned_indexada` (intercepto do Lasso −3,3839), correspondentes ao pipeline comentado `[string_indexer, vector_assembler, lr_custom]` (`Modelo_Logistico.py:428-431`), que usa o índice do StringIndexer como variável contínua. O CSV versionado é de outra versão (687 dummies, sem intercepto).
- **Como corrigir / no Databricks.** Um único modelo oficial, registrado no UC (`tcc_credito.ml.pd_scorecard@champion`), com coeficientes, intercepto e erros-padrão gerados a partir da run do MLflow. A planilha deixa de ser fonte de resultados.

#### DS-27 — Alinhamento de score sem derivação estatística (média · M)

- **Problema / evidência.** `20250702_Alinhamento_de_Modelo.py:348-361` com 11 cortes fixos (283 … 863) sem origem no código; `aux = 1000 + logit(PD) · 100/ln 2` (score alto = risco alto, contrário à convenção de mercado); DADOS_COM_SCORE pontuava a base inteira, com linhas duplicadas; `df_scored` não persistido.
- **Como corrigir.** Escala padrão de scorecard, com score alto = menor risco (ou documentar explicitamente a convenção invertida):

  - `Fator = PDO / ln 2`; `Offset = Score_alvo − Fator · ln(Odds_alvo)` (odds de bom para mau);
  - `Score = Offset − Fator · (β₀ + Σ βᵢ · WoEᵢ)` (o termo entre parênteses é o logit da PD);
  - pontos por atributo: `−Fator · (βᵢ · WoEᵢⱼ + β₀/k) + Offset/k`, com k variáveis.

  O optbinning implementa isso em `optbinning.scorecard.Scorecard(binning_process=bp, estimator=LogisticRegression(), scaling_method="pdo_odds", scaling_method_params={"pdo": 20, "odds": 50, "scorecard_points": 600})` (exemplo de parâmetros; escolha e justifique os seus). As **faixas de rating** são definidas em DES (por exemplo, 8 a 10 faixas com taxa de default monotônica e significativamente diferente entre vizinhas) e validadas em OOS/OOT (taxa por faixa, PSI das faixas).

### 4.6 Avaliação, estabilidade, calibração, desbalanceamento e interpretabilidade

#### Avaliação (resolve DS-26)

Uma função única, aplicada a DES, OOS, OOT e por MONTH/WEEK_NUM, sobre a tabela escorada (`case_id`, `particao`, `MONTH`, `WEEK_NUM`, `target`, `pd`, `score`). Como a tabela escorada tem 1.526.659 linhas e poucas colunas, é razoável trazê-la ao driver uma vez (≈ 1,5 milhão × 5 colunas) e calcular tudo com scikit-learn; o que deve ser evitado é coletar dados largos ou repetir coletas.

```python
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve

def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)          # trata empates corretamente (scores distintos)
    return float(np.max(tpr - fpr))

def metricas(d):
    y, p = d["target"].values, d["pd"].values
    if y.min() == y.max():
        return pd.Series({"n": len(y), "maus": int(y.sum())})
    auc = roc_auc_score(y, p)
    return pd.Series({"n": len(y), "maus": int(y.sum()), "taxa": y.mean(), "pd_media": p.mean(),
                      "auc": auc, "gini": 2 * auc - 1, "ks": ks(y, p),
                      "brier": brier_score_loss(y, p)})

sc = spark.table(f"{CAT}.gold.dados_com_score").select(
        "particao", "MONTH", "WEEK_NUM", "target", "pd").toPandas()
por_particao = sc.groupby("particao").apply(metricas)
por_safra = sc.groupby(["particao", "MONTH"]).apply(metricas)
por_semana = sc.groupby("WEEK_NUM").apply(metricas)
for nome, t in {"metricas_particao": por_particao, "metricas_safra": por_safra,
                "metricas_semana": por_semana}.items():
    mlflow.log_table(t.reset_index(), f"{nome}.json")
    spark.createDataFrame(t.reset_index()).write.mode("overwrite").saveAsTable(f"{CAT}.relatorios.{nome}")
```

Complementos para o TCC: intervalos de confiança da AUC (bootstrap estratificado ou DeLong) por partição; teste de DeLong para comparar logística e XGBoost na mesma amostra (OOT); PR-AUC como métrica auxiliar, dada a taxa de evento de 3,14%; tabela de decis (taxa de maus por decil de PD, em DES e OOT).

#### Estabilidade (resolve DS-04)

**Métrica de estabilidade da competição.** Pela descrição da competição Home Credit – Credit Risk Model Stability, calcula-se o Gini por WEEK_NUM, ajusta-se uma reta `gini = a · semana + b` e penalizam-se a queda e a variabilidade dos resíduos:

```python
def estabilidade_competicao(por_semana: pd.DataFrame) -> float:
    g = por_semana.dropna(subset=["gini"]).sort_index()
    x, y = g.index.values.astype(float), g["gini"].values
    a, b = np.polyfit(x, y, 1)
    residuos = y - (a * x + b)
    return float(np.mean(y) + 88.0 * min(0.0, a) - 0.5 * np.std(residuos))
```

Confirme a fórmula (coeficientes 88,0 e 0,5) na página de avaliação da competição antes de citá-la no TCC. Reporte também o gráfico de Gini por semana com a reta ajustada e as faixas de COVID (2020-03 em diante).

**PSI (score) e CSI (variáveis).** `PSI = Σ (Aᵢ − Eᵢ) · ln(Aᵢ / Eᵢ)`, com E = distribuição na DES e A = distribuição na safra comparada; referências usuais: < 0,10 estável, 0,10–0,25 atenção, > 0,25 instável. Cálculo em lote no Spark, para todas as variáveis WoE e todas as safras de uma vez:

```python
def psi_por_safra(df, cols, ref="DES", eps=1e-6):
    """df: base com particao, MONTH e as colunas binadas/WoE (valores discretos)."""
    longo = (df.select("particao", "MONTH", *[F.col(c).cast("string").alias(c) for c in cols])
               .unpivot(["particao", "MONTH"], cols, "variavel", "bin")
               .fillna({"bin": "Missing"}))
    dist = (longo.groupBy("variavel", "MONTH", "particao", "bin").count()
                 .withColumn("pct", F.col("count") /
                             F.sum("count").over(Window.partitionBy("variavel", "MONTH", "particao")))
                 .drop("count"))
    esperado = (longo.where(F.col("particao") == ref).groupBy("variavel", "bin").count()
                     .withColumn("pct_ref", F.col("count") /
                                 F.sum("count").over(Window.partitionBy("variavel")))
                     .drop("count"))
    # grade: cada (variavel, MONTH, particao) com todos os bins da referência -> bins ausentes = 0
    grade = dist.select("variavel", "MONTH", "particao").distinct().join(esperado, "variavel")
    return (grade.join(dist, ["variavel", "MONTH", "particao", "bin"], "left")
                 .fillna({"pct": 0.0})
                 .withColumn("c", (F.col("pct") - F.col("pct_ref")) *
                                  F.log((F.col("pct") + eps) / (F.col("pct_ref") + eps)))
                 .groupBy("variavel", "MONTH", "particao").agg(F.sum("c").alias("psi")))
```

Bins que aparecem numa safra mas não na referência ficam de fora da soma; com regras de binning ajustadas em DES isso não deve ocorrer, mas vale um `assert`. Acrescente o **IV por safra** e o **WoE por safra** das variáveis finais (como na aba out.WOE.Safra do template): uma variável cujo WoE muda de sinal entre safras não deve ficar no modelo.

#### Calibração

- **Diagnóstico**: curva de calibração por decil (PD média prevista × taxa observada) em DES, OOS e OOT; *calibration-in-the-large* por safra (PD média vs taxa observada); Brier; teste de Hosmer–Lemeshow (com cautela em amostras grandes, onde qualquer desvio é significativo).
- **Ajuste à safra-alvo** (mudança de prevalência, por exemplo de 3,09% em 2019 para ~2,19% em 2020-04..10): deslocar o intercepto
  `logit(p') = logit(p) + ln(π_alvo / (1 − π_alvo)) − ln(π_treino / (1 − π_treino))`.
- **Recalibração completa** (Platt ou isotônica) ajustada na OOS, nunca na OOT, se a curva mostrar distorção além do nível. Obrigatória se o XGBoost usar `scale_pos_weight` ou subamostragem.
- Para o TCC, deixe claro que a **ordenação** (AUC/Gini/KS) e a **calibração** são propriedades diferentes; o alinhamento atual (DS-27) não calibra nada.

#### Desbalanceamento (3,14% de maus)

- A logística por máxima verossimilhança lida bem com 3% de evento em ~750 mil linhas (cerca de 23 mil maus em DES no desenho A); **não** é necessário reamostrar.
- Se houver subamostragem dos bons (como em `Importancia_var_Numericas.py:627-629`, ≈ 41% de evento), corrija o intercepto por `ln(fração amostrada dos bons)` ou recalibre; senão as PDs ficam infladas.
- Pesos de classe (`scale_pos_weight`, `class_weight`) mudam a escala das probabilidades; só use com recalibração posterior.
- Métricas que não dependem do limiar (AUC, Gini, KS, PR-AUC) são as adequadas; a matriz de confusão com limiar 0,5 (padrão do Spark ML) não tem sentido aqui.

#### Interpretabilidade

- **Scorecard WoE** (modelo campeão): tabela de pontos por atributo, tabela de binning (n, %, taxa de maus, WoE) das variáveis finais, coeficientes com erro-padrão e VIF. É o formato natural para um TCC de Estatística e para o template de referência (abas out.WOE.Amostra, out.LINEARIDADE).
- **XGBoost** (desafiante): importâncias por ganho e **SHAP** (`shap.TreeExplainer`) numa amostra de DES e de OOT (por exemplo, 50 mil linhas), com gráficos de resumo e de dependência das principais variáveis; compare a direção dos efeitos com os WoE da logística.

  ```python
  import shap
  amostra = X_oot.sample(50_000, random_state=42)
  explicador = shap.TreeExplainer(clf)
  valores = explicador.shap_values(amostra)
  shap.summary_plot(valores, amostra, show=False)
  mlflow.log_figure(plt.gcf(), "shap_resumo_oot.png")
  ```

#### Documentação para o TCC (inclui DS-36)

Tabelas e figuras sugeridas, todas geradas pela task `relatorios` (ENG-25):

1. Volumetria e taxa de default por safra e partição (DES/OOS/OOT).
2. Inventário das fontes (linhas, colunas, coluna-timestamp do evento, cobertura na spine).
3. Funil de fontes e de variáveis (DS-09, DS-18), com o motivo de cada exclusão.
4. Tabelas de binning e WoE das variáveis finais; IV com e sem Missing; WoE por safra.
5. Coeficientes, erros-padrão, p-valores, VIF; tabela de pontos do scorecard.
6. Métricas por partição (AUC, Gini, KS, Brier, com IC95%), por safra e por semana; métrica de estabilidade da competição.
7. PSI do score e CSI das variáveis por safra; curva de calibração.
8. Faixas de score com taxa de default observada em DES, OOS e OOT.
9. Comparação logística × XGBoost (mesmas amostras, teste de DeLong) e SHAP.
10. Seção de "limitações e correções": o que mudou em relação à versão anterior (grão, vazamento, OOT), com os números de diagnóstico da fase 0.

#### DS-36 — Renomeações e traduções semanticamente erradas (média · P)

`20241215_Engenharia_c_SPARK.ipynb` célula 7 e V2 célula 25 renomeiam `pmts_dpd_1073P` para `dt_pgmnt_contr_atv` (data), `pmts_dpd_303P` para `dias_atraso_contr_atv` (ativo) e `pmts_month_158T` para `vl_pgmnt_vencido_contr_atv`; a aba "00 - Dicionario" de `docs/20241008_Projeto_TGA.xlsx` traduz `outstandingamount_354A` como "Data de abertura do cartão de débito". **Correção**: dicionário único gerado de `docs/feature_definitions.csv` **por nome** (não por posição), aplicado como comentário de coluna no UC (`COMMENT ON COLUMN`) nas tabelas bronze e propagado para as features derivadas pelo contrato de features; teste automático de que toda variável do modelo tem descrição.

#### Monitoramento (extensão opcional do TCC)

- Tabela `gold.dados_com_score` com `versao_modelo` e `particao`; métricas por safra recalculadas a cada execução.
- **Lakehouse Monitoring** (perfil de inferência) sobre a tabela escorada, com `timestamp_col = date_decision`, coluna de predição `pd` e rótulo `target`: gera automaticamente drift (PSI/KS) e métricas por janela de tempo, visualizadas num dashboard.
- Alertas simples (SQL alert) para PSI do score > 0,25 ou queda de Gini por safra abaixo de um limiar.

---

## 5. Arquitetura-alvo no Databricks

### 5.1 Visão geral

```mermaid
flowchart LR
    subgraph Fonte
        K[Kaggle API<br/>home-credit-credit-risk-model-stability]
    end
    subgraph Bronze["tcc_credito.bronze (Delta, esquema explícito)"]
        V[(Volume kaggle_raw<br/>parquet_files/train)]
        B0[train_base]
        B1[static_0 / static_cb_0]
        B2[applprev_1 / applprev_2]
        B3[credit_bureau_a_1 / a_2<br/>CLUSTER BY case_id]
        B4[credit_bureau_b_1 / b_2]
        B5[person_1 / person_2]
        B6[tax_registry_a/b/c_1]
        B7[deposit_1 / debitcard_1 / other_1]
    end
    subgraph Silver["tcc_credito.silver (1 linha por case_id)"]
        SP[spine<br/>case_id, date_decision, MONTH,<br/>WEEK_NUM, target, particao]
        F1[features_static]
        F2[features_applprev]
        F3[features_bureau_a]
        F4[features_bureau_b]
        F5[features_person]
        F6[features_tax_registry]
        F7[features_outros]
    end
    subgraph Gold["tcc_credito.gold"]
        G1[base_features]
        G2[base_woe]
        G3[dados_com_score]
    end
    subgraph ML["tcc_credito.ml + MLflow"]
        R[regras_binning<br/>contrato_features]
        M1[(pd_scorecard @champion)]
        M2[(pd_xgboost @challenger)]
    end
    subgraph Rel["tcc_credito.relatorios / eda"]
        T1[volumetria, funil, binning,<br/>coeficientes, métricas por safra/semana,<br/>PSI/CSI, calibração, faixas]
        D[Dashboard AI/BI]
    end
    K --> V --> B0 & B1 & B2 & B3 & B4 & B5 & B6 & B7
    B0 --> SP
    SP --> F1 & F2 & F3 & F4 & F5 & F6 & F7
    B1 --> F1
    B2 --> F2
    B3 --> F3
    B4 --> F4
    B5 --> F5
    B6 --> F6
    B7 --> F7
    SP & F1 & F2 & F3 & F4 & F5 & F6 & F7 --> G1
    G1 -->|fit só em DES| R
    R --> G2
    G1 --> G2
    G2 --> M1
    G1 --> M2
    M1 --> G3
    M2 --> G3
    G3 --> T1 --> D
```

### 5.2 Unity Catalog: catálogo, schemas e tabelas

| Schema | Tabelas (sugestão) | Grão | Observações |
|---|---|---|---|
| `bronze` | Volume `kaggle_raw`; `train_base`, `static_0`, `static_cb_0`, `applprev_1`, `applprev_2`, `credit_bureau_a_1`, `credit_bureau_a_2`, `credit_bureau_b_1`, `credit_bureau_b_2`, `person_1`, `person_2`, `tax_registry_a_1`, `tax_registry_b_1`, `tax_registry_c_1`, `deposit_1`, `debitcard_1`, `other_1` | como no Kaggle | Esquema explícito (datas DATE); comentários de coluna de `feature_definitions.csv`; `CLUSTER BY (case_id)` em `credit_bureau_a_1`, `credit_bureau_a_2`, `applprev_2`, `applprev_1`; validação de contagens do inventário. |
| `silver` | `spine`; `features_<fonte>` | 1 linha por case_id | PK informativa `case_id`; só chaves + features; contagens por janela e flags de presença. |
| `gold` | `base_features`, `base_woe`, `dados_com_score` | 1 linha por case_id | `particao` em todas; `dados_com_score` com `versao_modelo`. |
| `ml` | `contrato_features`, `regras_binning`; modelos registrados `pd_scorecard`, `pd_xgboost` | — | Modelos com alias `@champion`/`@challenger`. |
| `eda` | `inventario`, `perfil_variaveis`, `cobertura_safra` | longo | Substitui os xlsx da etapa 01. |
| `relatorios` | `volumetria_particao`, `funil_fontes`, `funil_selecao`, `binning_final`, `associacoes`, `coeficientes`, `metricas_particao`, `metricas_safra`, `metricas_semana`, `psi_variaveis`, `calibracao_decis`, `faixas_score` | longo | Fonte única das tabelas e figuras do TCC. |
| `legado` | checkpoints antigos (`base_join_7`, `base_categorizada`, `base_modelagem_tratada`, `dados_com_score`) | como estão | Somente leitura, para o diagnóstico da fase 0. |

Se o workspace não permitir criar catálogos, use um catálogo existente e prefixe os schemas (`tcc_bronze`, `tcc_silver`…).

### 5.3 Estrutura de pastas do repositório

```
tcc-risco-credito/
├── databricks.yml                  # bundle: variáveis, targets (dev/prod), includes
├── resources/
│   └── tcc_pipeline.job.yml        # Lakeflow Job com as tasks e o ambiente
├── pyproject.toml                  # dependências fixadas; build da wheel "tgb"
├── uv.lock                         # (ou requirements-lock.txt)
├── src/tgb/
│   ├── __init__.py
│   ├── config.py                   # catálogo/schemas, janelas, períodos, seeds (sem caminhos locais)
│   ├── io.py                       # ler/gravar tabelas UC, aplicar comentários, checar esquema
│   ├── contrato.py                 # metadados de fontes e features (coluna-timestamp, tipo, família)
│   ├── qualidade.py                # checks de unicidade, cobertura, point-in-time
│   ├── ingestao.py                 # Volume -> bronze (esquema explícito)
│   ├── spine.py                    # spine + partição DES/OOS/OOT
│   ├── features/
│   │   ├── comum.py                # features_point_in_time (janelas condicionais)
│   │   ├── static.py  applprev.py  bureau_a.py  bureau_b.py
│   │   ├── person.py  tax_registry.py  outros.py
│   ├── perfil.py                   # perfis vetorizados (EDA)
│   ├── binning.py                  # fit em DES, regras JSON, expr_woe
│   ├── selecao.py                  # funil, correlação entre WoE, V corrigido
│   ├── modelagem.py                # logística WoE (statsmodels/sklearn), XGBoost
│   ├── metricas.py                 # AUC, Gini, KS, Brier, PSI/CSI, estabilidade, calibração
│   ├── score.py                    # escala PDO, faixas
│   └── relatorios.py               # tabelas do TCC -> Delta, CSV/PNG
├── notebooks/                      # finos, formato fonte do Databricks (.py)
│   ├── 00_ingestao.py   01_spine.py   02_features.py   03_base.py
│   ├── 04_binning.py    05_selecao.py 06_modelos.py    07_avaliacao.py
│   ├── 08_score.py      09_relatorios.py
│   └── exploracao/                 # EDA livre, fora do Job
├── tests/
│   ├── conftest.py                 # SparkSession local
│   ├── test_features.py  test_binning.py  test_metricas.py  test_qualidade.py
├── reports/                        # só as saídas finais do TCC (geradas)
├── docs/                           # feature_definitions.csv, referências, template anonimizado
├── pipeline/_legado/               # código atual congelado + README do que cada arquivo fez
└── .github/workflows/ci.yml        # ruff + pytest + databricks bundle validate
```

### 5.4 Bundle e Job (exemplo)

O exemplo usa tasks de notebook (mais simples para quem está migrando) e ambiente serverless. Valide a sintaxe com `databricks bundle validate` na versão do CLI instalada; nomes de campos de ambiente mudam entre versões.

```yaml
# databricks.yml
bundle:
  name: tcc_risco_credito

include:
  - resources/*.yml

variables:
  catalog:
    description: Catálogo do Unity Catalog
    default: tcc_credito

targets:
  dev:
    mode: development
    default: true
    workspace:
      host: https://<seu-workspace>.cloud.databricks.com
```

```yaml
# resources/tcc_pipeline.job.yml
resources:
  jobs:
    tcc_pipeline:
      name: tcc_pipeline
      parameters:
        - name: catalog
          default: ${var.catalog}
      environments:
        - environment_key: padrao
          spec:
            environment_version: "2"          # confira a versão disponível no workspace
            dependencies:
              - optbinning==<versão testada>
              - statsmodels==<versão testada>
              - shap==<versão testada>
              - ../dist/*.whl                  # wheel do pacote tgb (ou use sys.path para src/)
      tasks:
        - task_key: ingestao
          notebook_task: {notebook_path: ../notebooks/00_ingestao.py}
        - task_key: spine
          depends_on: [{task_key: ingestao}]
          notebook_task: {notebook_path: ../notebooks/01_spine.py}
        - task_key: features
          depends_on: [{task_key: spine}]
          for_each_task:                       # uma iteração por fonte, em paralelo
            inputs: '["static","applprev","bureau_a","bureau_b","person","tax_registry","outros"]'
            concurrency: 4
            task:
              task_key: features_fonte
              notebook_task:
                notebook_path: ../notebooks/02_features.py
                base_parameters: {fonte: "{{input}}"}
        - task_key: base
          depends_on: [{task_key: features}]
          notebook_task: {notebook_path: ../notebooks/03_base.py}
        - task_key: binning
          depends_on: [{task_key: base}]
          notebook_task: {notebook_path: ../notebooks/04_binning.py}
        - task_key: selecao
          depends_on: [{task_key: binning}]
          notebook_task: {notebook_path: ../notebooks/05_selecao.py}
        - task_key: modelos
          depends_on: [{task_key: selecao}]
          notebook_task: {notebook_path: ../notebooks/06_modelos.py}
        - task_key: avaliacao
          depends_on: [{task_key: modelos}]
          notebook_task: {notebook_path: ../notebooks/07_avaliacao.py}
        - task_key: score
          depends_on: [{task_key: avaliacao}]
          notebook_task: {notebook_path: ../notebooks/08_score.py}
        - task_key: relatorios
          depends_on: [{task_key: score}]
          notebook_task: {notebook_path: ../notebooks/09_relatorios.py}
```

Notas:

- Em tasks de notebook serverless, as dependências também podem ser declaradas no próprio notebook (`%pip install`) ou no painel de ambiente; mantenha **uma** fonte da verdade (o bundle).
- `ingestao` depende de credenciais do Kaggle: guarde-as num **secret scope** (`dbutils.secrets.get("kaggle", "key")`), nunca no repositório. Alternativa: baixar localmente e enviar ao Volume com `databricks fs cp`.
- Se o treino do XGBoost precisar de mais memória que o serverless oferece, essa task pode rodar num **job cluster clássico** com Databricks Runtime ML LTS (o restante continua serverless).

### 5.5 Configurações e boas práticas de execução

| Tema | Recomendação |
|---|---|
| Compute | Serverless para jobs (Photon incluído, sem tuning de cluster); job cluster ML LTS só para treino pesado. |
| Configurações Spark | Não copiar os builders locais (memória, porta, host, `dynamicAllocation`, `autoBroadcastJoinThreshold=-1`). AQE e skew join já vêm ativos. |
| Joins | Deixar o AQE escolher; `F.broadcast(spine)` só se o plano mostrar necessidade. |
| Layout | Liquid clustering por `case_id` nas bronze grandes; sem `partitionBy` por data de foto; sem `coalesce(1)`. |
| Driver | Sem `collect`/`toPandas` de dados largos; permitido para tabelas resumidas e para a amostra colunar de DES no ajuste do binning. |
| Python UDF | Evitar (não usa Photon); usar funções nativas (`vector_to_array`, `max_by`, `percentile_approx`). `applyInPandas`/`mapInPandas` só quando a lógica for intrinsecamente Python (por exemplo, sketches do optbinning). |
| pandas API on Spark | Útil para EDA rápida com sintaxe pandas (`pyspark.pandas`), mas não para as features de produção. |
| MLflow | `mlflow.set_registry_uri("databricks-uc")`; autolog de sklearn/xgboost; `log_input` com a versão Delta da base; modelos com assinatura; alias `@champion`. |
| Feature Engineering in UC | Opcional: registrar `silver.features_*` como feature tables (PK `case_id`) e usar `FeatureLookup` no treino; útil para mostrar linhagem modelo ↔ features. |
| Custos | Execuções de desenvolvimento com amostra por hash (`pmod(xxhash64(case_id), 100) < 5`); job completo só para as versões finais. |

---

## 6. Roteiro em fases, com checklist

### Fase 0 — Governança, congelamento e diagnóstico (1 semana)

Objetivo: proteger o repositório, preparar o workspace e **quantificar** os problemas atuais com os checkpoints legados (os números entram no TCC como justificativa da refatoração).

- [ ] Confirmar autorização sobre `docs/20241112_Report_terceiro_Modelo_ALTA_UTLZ_V6.xlsx`; se não houver, remover do histórico e manter só um template anonimizado (ENG-31).
- [ ] Criar branch de refatoração; mover o código atual para `pipeline/_legado/` com um README de uma linha por arquivo (ENG-35).
- [ ] Adicionar `nbstripout` e ruff no pre-commit; fixar dependências (ENG-09, ENG-32).
- [ ] Criar catálogo/schemas (seção 5.2), Volume `kaggle_raw` e secret scope do Kaggle.
- [ ] Subir os checkpoints legados para `tcc_credito.legado` e medir (SQL abaixo): linhas, casos distintos e maus em `base_join_7`, `base_categorizada`, `base_modelagem_tratada`, `dados_com_score` (DS-01; dúvidas 10-11 da seção 7).
- [ ] Medir, por tabela auxiliar, a distribuição de `data_evento − date_decision` (DS-02; dúvida 13 da seção 7).
- [ ] Registrar o baseline atual (AUC treino 0,624; KS teste 0,1783) como "resultado anterior, não comparável".

```sql
-- Diagnóstico do grão (DS-01)
SELECT COUNT(*) AS linhas, COUNT(DISTINCT case_id) AS casos, SUM(target) AS maus
FROM tcc_credito.legado.base_modelagem_tratada;

SELECT n_linhas_por_caso, COUNT(*) AS casos
FROM (SELECT case_id, COUNT(*) AS n_linhas_por_caso
      FROM tcc_credito.legado.base_join_7 GROUP BY case_id)
GROUP BY n_linhas_por_caso ORDER BY n_linhas_por_caso;

-- Vazamento potencial em tax_registry_a (DS-02)
SELECT percentile_approx(datediff(t.recorddate_4527225D, b.date_decision),
                         array(0.01, 0.5, 0.9, 0.99, 1.0), 10000) AS dist_dias,
       AVG(CASE WHEN t.recorddate_4527225D >= b.date_decision THEN 1 ELSE 0 END) AS pct_pos_decisao
FROM tcc_credito.bronze.tax_registry_a_1 t
JOIN tcc_credito.bronze.train_base b USING (case_id);
```

**Critério de pronto**: tabela de diagnóstico gravada em `relatorios.diagnostico_legado` e repositório sem material sensível.

### Fase 1 — Quick wins e fundação no Databricks (1 a 2 semanas)

- [ ] `tgb/config.py` com catálogo, schemas, janelas e períodos (sem caminhos locais) (ENG-10, ENG-29).
- [ ] `ingestao.py`: bronze por fonte, esquema explícito, prefixos exatos, contagens validadas contra o inventário (ENG-12, ENG-13, ENG-14).
- [ ] Comentários de coluna a partir de `feature_definitions.csv` (DS-36).
- [ ] `spine.py`: spine com 1.526.659 linhas e partição por hash, desenho A de 4.0 (DS-04, DS-05, ENG-30).
- [ ] `qualidade.py` + testes unitários das funções de base (ENG-07).
- [ ] Bundle com as tasks `ingestao` e `spine`; CI com ruff, pytest e `bundle validate`.
- [ ] Quick wins de código que serão reaproveitados: `strip()` nas listas (ENG-28), logit protegido, `vector_to_array`, KS por `roc_curve`.

**Critério de pronto**: `bronze.*` e `silver.spine` gerados por Job, com volumetria por partição e safra gravada.

### Fase 2 — Refatoração das features e reprocessamento (2 a 4 semanas)

- [ ] Documentar a coluna-timestamp do evento de cada tabela no contrato de features (DS-14).
- [ ] `features/comum.py` com `features_point_in_time` e testes (evento no dia da decisão, depois da decisão, sem histórico, depth 2) (ENG-15, DS-02, DS-13, DS-15, DS-32).
- [ ] Uma tabela `silver.features_<fonte>` por fonte, incluindo bureau a/b, person (requerente), deposit, debitcard, other e as depth 2 (DS-18, DS-16, DS-34).
- [ ] Depth 0 sem janela; sem num_letras; sem pivot por `num_group1`; regras determinísticas (`max_by`) (DS-11, DS-12, DS-17).
- [ ] Sentinelas → nulo com flag (DS-31); contagens e flags de presença (DS-33).
- [ ] `gold.base_features` por join único com asserts de unicidade e contagem = 1.526.659 (ENG-03, DS-01).
- [ ] Perfis vetorizados e cobertura por safra em `eda.*` (ENG-11, DS-06, DS-19, DS-20).

**Critério de pronto**: `gold.base_features` com 1 linha por caso, teste point-in-time passando para todas as fontes e cobertura por safra documentada.

### Fase 3 — Remodelagem (2 a 3 semanas)

- [ ] Binning em DES com `auto_asc_desc`, `min_bin_size`, `max_pvalue`, categóricas com `cat_cutoff`; status registrado; regras em JSON/Delta; `gold.base_woe` gerada por um `select` (DS-03, DS-07, DS-22, DS-35, ENG-21, ENG-17, ENG-18).
- [ ] Funil de seleção codificado e registrado (qualidade → IV → PSI → redundância entre WoE → stepwise/VIF) (DS-09, DS-08, DS-11, DS-23, DS-24, DS-25, ENG-19).
- [ ] Logística WoE com `statsmodels` (coeficientes, EP, p-valor, VIF; todos os coeficientes negativos) registrada no UC como `@champion` (DS-10, DS-30, ENG-26).
- [ ] XGBoost desafiante com as mesmas partições, nulos nativos, early stopping na OOS, Optuna + MLflow, SHAP (DS-28, DS-29).
- [ ] Avaliação por partição, safra e semana; métrica de estabilidade da competição; PSI/CSI; IC95% e DeLong (DS-04, DS-26).
- [ ] Calibração (diagnóstico + ajuste de intercepto à safra-alvo) e escala PDO com faixas definidas em DES (DS-27).
- [ ] `gold.dados_com_score` com `versao_modelo` (ENG-26).

**Critério de pronto**: dois modelos registrados, comparados nas mesmas amostras, com todas as métricas em `relatorios.*` e no MLflow.

### Fase 4 — Documentação e entrega (1 a 2 semanas)

- [ ] Task `relatorios` gerando as 10 tabelas/figuras de 4.6 em `reports/` (ENG-25).
- [ ] README reescrito a partir do DAG do Job (ENG-34); dicionário do modelo gerado do contrato de features.
- [ ] Texto do TCC: metodologia (spine, point-in-time, partições), funil, resultados, estabilidade, calibração, limitações, comparação com a versão anterior (números da fase 0).
- [ ] Corrigir no texto as afirmações baseadas em números errados (por exemplo, "~10×" do CSV vs parquet, ENG-33).
- [ ] Opcional: Lakehouse Monitoring e dashboard AI/BI sobre `relatorios.*`.

**Critério de pronto**: execução completa do Job a partir dos dados brutos reproduz todas as tabelas do TCC.

---

## 7. Itens em aberto e dúvidas a confirmar

Consolidadas a partir da seção 5 (lacunas e dúvidas) do mapa mestre, agrupadas por tema, com as dúvidas específicas da migração para o Databricks no fim (25-30). As da fase 0 (10-17) podem ser respondidas com consultas sobre os checkpoints legados.

**Origem e conteúdo dos artefatos legados**

1. Qual processo gerou a BASE_MODELAGEM_TRATADA? Ela tem target, MONTH, WEEK_NUM, date_decision e tipo_amostra? Quantas linhas e colunas?
2. Onde as saídas do APPLVET_AUT (480 diretórios) foram empilhadas em `applrev_numericas`/`applrev_categoricas`, e onde "3.0M" virou "3_0M"?
3. Qual versão de cada pasta de FEATURES_COMPLETAS alimentou a base_join_7? (Nenhum notebook salvo reproduz 5.413.133 linhas nem as dimensões de applprev e tax_registry.)
4. Quando e de qual pasta foi feita a cópia TEMP_DIR → FEATURES_JANELA?
5. Origem da base externa do IV (`BASE_FINAL_v3*.csv`) e significado de `var_resposta`.
6. Qual código gerou cada perfil de `bases_iniciais`, e a contaminação de `static.xlsx` influenciou a escolha das 36 features de static?
7. Origem dos cortes do alinhamento (283 … 863) e se a convenção "score alto = risco alto" é intencional.
8. Os PNGs de ROC/KS e a DADOS_COM_SCORE vieram da execução com CrossValidator? Qual `regParam` foi escolhido? Existem logs fora do repositório (AUC de teste, métricas do XGBoost)?
9. Qual versão do logístico foi usada no texto atual do TCC (planilha: Ridge 260 / Lasso 34 com `_indexada`; CSV: 687 dummies)?

**Grão, cobertura e dados** (a responder na fase 0, no Databricks)

10. Quantas linhas por case_id há em base_join_7 e BASE_MODELAGEM_TRATADA, e qual tabela causou a duplicação (applrev_completa, static_cb com Data_referencia recalculada ou outra)?
11. Os 577.562 casos fora de 201906–202003 permaneceram na base de modelagem?
12. O bloco do join 4 (`20250402_Base_Final.py:343-352`) rodou como está? Por que bureau_a1 não foi juntado?
13. As datas posteriores à `date_decision` (tax_registry, bureau, applprev) são artefato do deslocamento de datas da base Kaggle ou eventos futuros reais? Isso define a regra point-in-time por tabela.
14. Em quantos casos tax_registry_a_1 tem `num_group1 = 0`?
15. As 167 variáveis de bin único vieram de status INFEASIBLE do solver ou de constantes?
16. `num_group1` preserva ordem cronológica em alguma tabela?
17. Qual é a coluna-timestamp correta de cada tabela auxiliar? Para `credit_bureau_a_2`, o `feature_definitions.csv` indica `pmts_year_1139T` + `pmts_month_706T` (contratos ativos, DPD em `pmts_dpd_1073P`) e `pmts_year_507T` + `pmts_month_158T` (contratos encerrados, DPD em `pmts_dpd_303P`). Como as descrições de `num_group1` no dicionário são inconsistentes, confirmar nos dados que ano e mês de cada conjunto vêm preenchidos nas mesmas linhas.

**Decisões metodológicas**

18. Desenho de validação: adotar o desenho A (desenvolvimento 2019, OOT 2020 em dois blocos) ou outro? A orientação do TCC exige OOT pós-COVID?
19. O objetivo principal do TCC é discriminação (Gini) ou estabilidade (métrica da competição)? Isso muda o critério de escolha entre logística e XGBoost.
20. Convenção da escala de score (alto = bom ou alto = mau) e número de faixas.
21. Limiar de IV, PSI e correlação no funil (sugestões em DS-09): confirmar com o orientador.
22. O XGBoost é desafiante obrigatório ou opcional no escopo do TCC?

**Ambiente e governança**

23. O repositório GitHub é público? Há autorização para o relatório do terceiro?
24. Quem mais terá acesso ao workspace e ao catálogo (orientador, banca)? Definir `GRANT` de leitura em `relatorios`.

**Databricks (novas)**

25. Qual o tipo de workspace (Free Edition, trial, institucional, empresa)? Há Unity Catalog, permissão para criar catálogo e compute serverless para jobs? Há cotas que limitem o reprocessamento de `credit_bureau_a_2` (188.298.452 linhas)?
26. O workspace tem acesso de saída à internet (download direto do Kaggle) ou os arquivos serão enviados ao Volume a partir da máquina local?
27. Qual Databricks Runtime ou versão de ambiente serverless será fixada? (As execuções originais foram locais, Windows, Python 3.11, driver de 8-12 GB; os tempos precisam ser medidos de novo após a refatoração.)
28. Há orçamento ou limite de DBUs? Isso define se o desenvolvimento usa amostra por hash e se o Job completo roda só nas versões finais.
29. Feature Engineering in UC e Lakehouse Monitoring estão habilitados no workspace? (Ambos são opcionais neste plano.)
30. O desenvolvimento local continuará (Databricks Connect + VS Code) ou será todo no workspace (Git folders)?

---

*Documento gerado a partir do mapa mestre do projeto (catálogo de 72 problemas verificados) e de leitura pontual do código. Nada foi executado; todos os números citados vêm de saídas salvas, relatórios ou planilhas do repositório.*
