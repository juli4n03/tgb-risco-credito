# Crédito: parâmetros e convenções do projeto

<!-- Equivalente ao ~/.claude/local/credito.md, lido pela skill analise-credito. A base do Kaggle não traz
custos, funding nem moeda: todo parâmetro econômico abaixo é PREMISSA, e toda análise mostra a sensibilidade
a ele (tornado do credit_analytics). Os valores padrão do credit_analytics são de outra operação (CDC Lojas)
e NÃO valem aqui. -->

## Parâmetros
| parâmetro | valor | status | fonte |
|---|---|---|---|
| moeda | unidades monetárias da base (u.m.) | fato | Kaggle não informa a moeda; não converter para R$ |
| valor do crédito | `st__credamount_770A` | fato (verificar nulos) | dado do contrato atual |
| parcela | `st__annuity_780A` | fato (verificar nulos) | dado do contrato atual |
| número de parcelas | `st__pmtnum_254L` | fato: 3 a 60; nulo só em REL (44.954) | dado do contrato atual |
| taxa do contrato | `st__eir_270L` | **anual** (confirmado em 22/10/2026) | PMT com `eir/12` reproduz a parcela: erro mediano 5,7% (0,12% em COL) contra 310% supondo mensal; perfil do agente `dados` em `documentacao/fase_3_1/perfil_dados.md` |
| tipo de crédito | `st__credtype_322L` | fato: COL, CAL, REL | REL = rotativo (sem `eir` nem `pmtnum`); COL com `eir = 0` é juro zero de verdade (28,2% da base) |
| taxa de desconto (hurdle) | a definir na fase 3.3 | **premissa** | sensibilidade obrigatória |
| custo de funding | a definir na fase 3.3 | **premissa** | sensibilidade obrigatória |
| perda dado o default (LGD) | a definir na fase 3.3 | **premissa** | sensibilidade obrigatória |
| mínimo por faixa | 100 casos | regra das skills | `analise-credito`, `data-science` |

## Convenções
- Escala de risco: PD alta = pior. No Yggdrasil, `score` alto = **melhor** (score invertido, escala 1000); as funções
  de `yggdrasil.metrics` esperam valor alto = mais risco, então recebem `-score` ou a PD.
- WoE = ln(%bons / %maus): WoE positivo concentra bons (mesma convenção na V2, no `data_profiler` e no Yggdrasil).
- Faixas da V2: `faixa_scorecard` A–J por decis de DES, A = menor risco.
- Target: `target` da `spine` (definição do Kaggle; janela de performance não informada). Todas as safras de
  2019–2020 entram como maduras porque a competição as entrega rotuladas.
- Toda tabela e gráfico diz a direção da escala.

## Divergências conhecidas
- O `target` é comportamental (default posterior à decisão) sem data de default: não dá para montar curva de safra,
  hazard ou roll rate. A economia da fase 3.3 é **backtest** (target realizado) e **forward** (PD do modelo),
  sempre dito qual.

- Economia **por tipo de crédito**: REL não tem prazo nem taxa (não cabe no PMT; tratar à parte ou fora do corte); em CAL a
  parcela observada fica ~14% acima da teórica em todos os prazos (tarifa/seguro embutido?), então receita de CAL vem da
  parcela observada, não da taxa; nulo de `eir` não vira 0 (misturaria REL com COL sem juros).
- O mix muda no tempo (REL 12,9% em 2019 → 9,4% no OOT_B; CAL 21,1% → 27,6%): agregados sempre `by=` tipo e faixa de risco.

## Pendências abertas
1. Definir as premissas econômicas da fase 3.3 (hurdle, funding, LGD) e as faixas de sensibilidade.
