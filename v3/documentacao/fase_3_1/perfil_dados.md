# Perfil de dados — fase 3.1 (base_features × dados_com_score)

Gerado em 2026-10-22 pelo agente `dados` (somente leitura). Engine: Databricks Free Edition, SQL warehouse,
consultas via `v3.lib.extracao.consultar`. Todas as consultas são agregadas ou com `LIMIT`; o texto integral está na
seção "Consultas para reprodução".

## Resumo

| item | resultado |
|---|---|
| grão `base_features` | `case_id` único: 1.526.659 linhas = 1.526.659 distintos, 0 nulos |
| grão `dados_com_score` | `case_id` único: 1.526.659 linhas = 1.526.659 distintos, 0 nulos |
| join on `case_id` | **1:1**, 1.526.659 com par, 0 sem par em cada lado |
| metadados repetidos nas duas tabelas | idênticos: 0 divergências em `target`, `particao`, `periodo`, `MONTH`, `WEEK_NUM`, `date_decision` |
| escala | 1,53 M linhas × 1.239 colunas; 4 blocos (DES/OOS/OOT_A/OOT_B), 22 safras |
| sinal de engine | recorte do contrato (5 `st__` + metadados + PDs ≈ 20 colunas) → **cabe local**; a tabela larga inteira (1.232 features) → **candidata a PySpark** (ou Polars lazy a partir de parquet) |
| maturidade | todas as 22 safras (201901–202010) com `target` preenchido (0 nulos); última safra 202010 (só até 05/10/2020, 8.592 casos) |
| eir | **anual** (taxa nominal anual, parcela = PMT(credamount, eir/12, pmtnum)) |

## Schema

- `base_features`: 1.239 colunas = 7 metadados (`case_id` LONG, `date_decision` DATE, `MONTH` INT, `WEEK_NUM` INT,
  `target` INT, `periodo` STRING, `particao` STRING) + **1.232 features** com `__` no nome (o `empresa.md` diz 1.217;
  a diferença de 15 coincide com o prefixo `tem__`, 15 colunas — conferir se `tem__` foi acrescentado depois do texto).
- Prefixos: ba 345, bb 238, ap 193, st 155, ba2 79, cb 39, pe2 31, ap2 28, dc 28, pe 27, bb2 20, dp 16, tem 15, fb 8,
  fac 8, ot 2.
- Variáveis do contrato: `st__annuity_780A` DOUBLE, `st__credamount_770A` DOUBLE, `st__eir_270L` DOUBLE,
  `st__pmtnum_254L` DOUBLE (inteiro na prática), `st__credtype_322L` STRING.
- `dados_com_score`: os 7 metadados + `pd_scorecard`, `pd_xgboost`, `pd_xgboost_mono`, `pd_lightgbm_mono`,
  `pd_catboost`, `pd_ebm`, `score_scorecard` (DOUBLE), `faixa_scorecard` (STRING), `gerado_em` (TIMESTAMP, único:
  2026-10-16 20:01:08 UTC). Nenhum nulo nos PDs e no score em nenhuma partição.

## Escala no recorte

| particao | periodo | linhas | maus | taxa | MONTH | date_decision | WEEK_NUM |
|---|---|---:|---:|---:|---|---|---|
| DES | DEV | 749.528 | 23.130 | 3,086% | 201901–201912 | 2019-01-01 – 2019-12-31 | 0–52 |
| OOS | DEV | 321.234 | 9.918 | 3,087% | 201901–201912 | 2019-01-01 – 2019-12-31 | 0–52 |
| OOT | OOT_A | 222.681 | 9.829 | 4,414% | 202001–202003 | 2020-01-01 – 2020-03-31 | 52–65 |
| OOT | OOT_B | 233.216 | 5.117 | 2,194% | 202004–202010 | 2020-04-01 – 2020-10-05 | 65–91 |
| **total** | | **1.526.659** | **47.994** | 3,144% | | | |

Maus por partição: DES 23.130, OOS 9.918, OOT 14.946. Observação: `WEEK_NUM` 52 e 65 aparecem em dois blocos
(fronteiras de semana atravessando o corte de período).

Média dos PDs da V2 vs taxa observada: DES pd_scorecard 0,03086 / lgbm_mono 0,03092 / taxa 0,03086; OOS 0,03096 /
0,03106 / 0,03087; OOT 0,03209 / 0,03496 / 0,03278.

## Maturidade (safras)

Todas as safras têm `target` preenchido (0 nulos). Taxa por `MONTH`:

| MONTH | n | maus | taxa |
|---|---:|---:|---:|
| 201901 | 75.529 | 1.963 | 2,60% |
| 201902 | 63.064 | 1.727 | 2,74% |
| 201903 | 69.147 | 1.850 | 2,68% |
| 201904 | 72.012 | 2.121 | 2,95% |
| 201905 | 64.594 | 2.132 | 3,30% |
| 201906 | 94.398 | 2.431 | 2,58% |
| 201907 | 97.566 | 2.679 | 2,75% |
| 201908 | 98.741 | 2.639 | 2,67% |
| 201909 | 98.706 | 3.359 | 3,40% |
| 201910 | 95.149 | 3.663 | 3,85% |
| 201911 | 115.845 | 4.132 | 3,57% |
| 201912 | 126.011 | 4.352 | 3,45% |
| 202001 | 86.750 | 3.537 | 4,08% |
| 202002 | 75.183 | 3.520 | 4,68% |
| 202003 | 60.748 | 2.772 | 4,56% |
| 202004 | 8.289 | 179 | 2,16% |
| 202005 | 28.725 | 635 | 2,21% |
| 202006 | 45.962 | 1.128 | 2,45% |
| 202007 | 28.912 | 660 | 2,28% |
| 202008 | 50.831 | 994 | 1,96% |
| 202009 | 61.905 | 1.332 | 2,15% |
| 202010 | 8.592 | 189 | 2,20% |

Safras pequenas: 202004 (8.289) e 202010 (8.592, mês parcial até 05/10). O target do Kaggle já vem rotulado para
todos os casos; não há janela de observação incompleta visível nos dados (sem queda de taxa no fim da série).

## Sentinelas nas variáveis do contrato

| variável | nulos | mín | p1 | p50 | p99 | máx | zeros | outros |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `st__credamount_770A` | 0 | 2.000 | 6.600 | 35.200 | 200.000 | 950.000 | 0 | 8 linhas = 9999 (valor plausível, não sentinela); modas em valores redondos (100.000: 58.872; 40.000: 36.221) |
| `st__annuity_780A` | 0 | 80,8 | 712,6 | 3.151,6 | 14.567,8 | 106.007 | 0 | 10 linhas = 9999 (plausível); moda 6.000 com 11.648 |
| `st__pmtnum_254L` | 44.954 (2,9%) | 3 | 6 | 12 | 48 | 60 | 0 | todos inteiros; modas 12 (529.992), 24, 6, 18, 36 |
| `st__eir_270L` | 190.833 (12,5%) | 0 | 0 | 0,4005 | 0,45 | 0,45 | **430.681 (28,2%)** | teto em 0,45 com 315.078 casos (20,6%); valores discretos (0,42; 0,39; 0,4005; 0,433…) |
| `st__credtype_322L` | 1 | — | — | — | — | — | — | COL 988.376 (3,11% maus), CAL 345.980 (3,34%), REL 192.302 (2,99%); sem strings vazias, `'NULL'`, `a55475b1` |

Nenhum valor negativo; nenhum 9999/999/-1 relevante. Os "valores especiais" são estruturais, ligados ao tipo de
crédito:

| credtype | n | eir nulo | eir = 0 | eir > 0 | pmtnum nulo | taxa maus eir nulo / zero / >0 |
|---|---:|---:|---:|---:|---:|---|
| COL | 988.376 | 0 | 429.243 | 559.133 | 0 | — / 2,60% / 3,49% |
| CAL | 345.980 | 0 | 0 | 345.980 | 0 | — / — / 3,34% |
| REL | 192.302 | 190.833 | 1.438 | 31 | 44.954 | 2,99% / 3,27% / 0% |
| nulo | 1 | 0 | 0 | 1 | 0 | — |

- **eir = 0 é real, não sentinela:** 43% dos COL têm juro zero e, neles, a parcela ≈ credamount/pmtnum (erro relativo
  mediano 4,7%; total pago / crédito: p10 1,00, p50 1,05, p90 1,24). Taxa de maus menor (2,60% vs 3,49%).
- **eir nulo = REL (revolvente):** 99,2% dos nulos de eir e 100% dos nulos de pmtnum são REL; para REL a fórmula de
  PMT não se aplica.
- Mix muda no tempo: % REL 12,9 (DEV) → 14,7 (OOT_A) → 9,4 (OOT_B); % CAL 21,1 → 24,9 → 27,6; % eir = 0 29,6 → 26,8
  → 23,2. Os nulos de eir por bloco (12,8 / 14,5 / 9,3%) seguem o % REL.

## eir: anual ou mensal

Teste em 905.145 casos com credamount, annuity, pmtnum e eir > 0, comparando a parcela observada com
PMT(c, r, n) = c·r / (1 − (1+r)^−n):

| credtype | n | erro rel. mediano, r = eir/12 (eir anual) | erro rel. mediano, r = eir (eir mensal) | erro sem juros (c/n) | % com erro < 5%, anual / mensal |
|---|---:|---:|---:|---:|---|
| todos | 905.145 | **5,7%** | 310% | 25,7% | 49,0% / 0,1% |
| COL | 559.133 | **0,12%** | 290% | 20,7% | 61,9% / 0,2% |
| CAL | 345.980 | 14,0% | 445% | 40,6% | 28,2% / 0,0% |
| REL | 31 | 30,5% | 292% | 39,4% | 16,1% / 0,0% |

**Conclusão: eir é taxa nominal anual** (divide por 12 para a taxa mensal). Em COL a parcela teórica bate com a
observada (erro mediano 0,12%). Em CAL a parcela teórica fica sistematicamente ~14% abaixo da observada, em todos os
prazos (n = 6: −8%; n = 12: −15%; n = 24: −14%; n = 48: −16%) — compatível com seguro/tarifa embutidos na parcela ou
com eir sendo taxa "efetiva" que não inclui todos os encargos; mesmo assim a hipótese mensal erra por 4–5×.
Total pago / crédito (a·n/c): p1 1,10, p10 1,16, p50 1,34, p90 2,02, p99 2,89.

## Surpresas para a próxima fase

1. Contagem de features é 1.232, não 1.217 (diferença = 15 colunas `tem__`).
2. `st__eir_270L` tem 3 regimes: nulo (REL), 0 (COL sem juros, real) e > 0 com teto em 0,45 (20,6% da base). Imputar
   0 nos nulos ou tratar 0 como faltante mistura populações com taxas de maus diferentes.
3. Para CAL a fórmula PMT com eir/12 subestima a parcela em ~14%: qualquer variável derivada (parcela teórica, custo
   efetivo) deve ser calculada por credtype ou calibrada.
4. Mix de produto (REL ↓, CAL ↑) muda no OOT_B: risco de instabilidade em variáveis dependentes de credtype.
5. 1 linha com `st__credtype_322L` nulo (eir > 0).
6. `WEEK_NUM` 52 e 65 aparecem em dois blocos de período (corte por mês, não por semana).
7. Tarefa de modelagem/seleção: o notebook deve usar a skill `data-profiler` para o perfil completo das features.

## Consultas para reprodução

Executadas com `v3.lib.extracao.consultar(sql)` (SQL Statements API, warehouse do projeto).

```sql
-- schema
SELECT column_name, data_type FROM workspace.information_schema.columns
WHERE table_schema='tcc_gold' AND table_name='dados_com_score' ORDER BY ordinal_position;

SELECT column_name, data_type, ordinal_position FROM workspace.information_schema.columns
WHERE table_schema='tcc_gold' AND table_name='base_features'
  AND (instr(column_name,'__')=0 OR column_name IN ('st__credamount_770A','st__annuity_780A','st__pmtnum_254L','st__eir_270L','st__credtype_322L'))
ORDER BY ordinal_position;

SELECT count(*) n, count_if(instr(column_name,'__')>0) n_feat FROM workspace.information_schema.columns
WHERE table_schema='tcc_gold' AND table_name='base_features';

SELECT split(column_name,'__')[0] prefixo, count(*) n FROM workspace.information_schema.columns
WHERE table_schema='tcc_gold' AND table_name='base_features' AND instr(column_name,'__')>0 GROUP BY 1 ORDER BY 2 DESC;

-- grão
SELECT count(*) n, count(distinct case_id) nd, count_if(case_id IS NULL) nnull FROM workspace.tcc_gold.base_features;
SELECT count(*) n, count(distinct case_id) nd, count_if(case_id IS NULL) nnull FROM workspace.tcc_gold.dados_com_score;

-- join e chaves sem par
SELECT count_if(b.case_id IS NOT NULL AND s.case_id IS NOT NULL) ambos, count_if(s.case_id IS NULL) so_bf, count_if(b.case_id IS NULL) so_sc
FROM (SELECT DISTINCT case_id FROM workspace.tcc_gold.base_features) b
FULL OUTER JOIN (SELECT DISTINCT case_id FROM workspace.tcc_gold.dados_com_score) s ON b.case_id=s.case_id;

-- consistência dos metadados entre as tabelas
SELECT count_if(b.target <> s.target OR (b.target IS NULL) <> (s.target IS NULL)) dif_target, count_if(b.particao <> s.particao) dif_particao,
       count_if(b.periodo <> s.periodo) dif_periodo, count_if(b.MONTH <> s.MONTH) dif_month, count_if(b.WEEK_NUM <> s.WEEK_NUM) dif_week,
       count_if(b.date_decision <> s.date_decision) dif_date
FROM workspace.tcc_gold.base_features b JOIN workspace.tcc_gold.dados_com_score s ON b.case_id = s.case_id;

-- escala
SELECT particao, periodo, count(*) n, sum(target) maus, round(avg(target)*100,3) taxa_pct, count_if(target IS NULL) target_nulo,
       min(MONTH) mes_min, max(MONTH) mes_max, min(date_decision) dmin, max(date_decision) dmax, min(WEEK_NUM) wmin, max(WEEK_NUM) wmax
FROM workspace.tcc_gold.base_features GROUP BY 1,2 ORDER BY 1,2;

-- maturidade
SELECT MONTH, count(*) n, sum(target) maus, round(avg(target)*100,3) taxa_pct, count_if(target IS NULL) target_nulo,
       min(particao) pmin, max(particao) pmax, min(periodo) permin, max(periodo) permax
FROM workspace.tcc_gold.base_features GROUP BY 1 ORDER BY 1;

-- PDs da V2
SELECT particao, count(*) n, count_if(pd_scorecard IS NULL) nn_sc, count_if(pd_xgboost IS NULL) nn_xgb, count_if(pd_xgboost_mono IS NULL) nn_xgbm,
       count_if(pd_lightgbm_mono IS NULL) nn_lgbm, count_if(pd_catboost IS NULL) nn_cat, count_if(pd_ebm IS NULL) nn_ebm, count_if(score_scorecard IS NULL) nn_score,
       min(pd_scorecard) min_pd, max(pd_scorecard) max_pd, round(avg(pd_scorecard),5) media_pd_sc, round(avg(pd_lightgbm_mono),5) media_pd_lgbm,
       round(avg(target),5) taxa, min(gerado_em) g_min, max(gerado_em) g_max
FROM workspace.tcc_gold.dados_com_score GROUP BY 1 ORDER BY 1;

-- sentinelas (uma por variável; mesmo padrão para annuity e pmtnum)
SELECT count(*) n, count_if(st__credamount_770A IS NULL) nulos, min(st__credamount_770A) mn, max(st__credamount_770A) mx,
       percentile_approx(st__credamount_770A, array(0.01,0.5,0.99)) p, count_if(st__credamount_770A = 0) zeros, count_if(st__credamount_770A < 0) neg,
       count_if(st__credamount_770A IN (9999,99999,999999,9999999,-1,-9999)) sent9
FROM workspace.tcc_gold.base_features;

SELECT count_if(st__pmtnum_254L IS NULL) nulos, min(st__pmtnum_254L) mn, max(st__pmtnum_254L) mx,
       percentile_approx(st__pmtnum_254L, array(0.01,0.5,0.99)) p, count_if(st__pmtnum_254L = 0) zeros, count_if(st__pmtnum_254L < 0) neg,
       count_if(st__pmtnum_254L <> floor(st__pmtnum_254L)) nao_inteiro, count_if(st__pmtnum_254L IN (999,9999,-1)) sent9
FROM workspace.tcc_gold.base_features;

SELECT count_if(st__eir_270L IS NULL) nulos, min(st__eir_270L) mn, max(st__eir_270L) mx,
       percentile_approx(st__eir_270L, array(0.01,0.05,0.25,0.5,0.75,0.95,0.99)) p, count_if(st__eir_270L = 0) zeros, count_if(st__eir_270L < 0) neg,
       count_if(st__eir_270L > 1) maior_1, count_if(st__eir_270L IN (9999,999,-1)) sent9
FROM workspace.tcc_gold.base_features;

-- valores mais frequentes (idem para credamount, annuity, pmtnum)
SELECT st__eir_270L v, count(*) n FROM workspace.tcc_gold.base_features GROUP BY 1 ORDER BY 2 DESC LIMIT 15;

SELECT st__credtype_322L v, count(*) n, sum(target) maus, round(avg(target)*100,3) taxa_pct FROM workspace.tcc_gold.base_features GROUP BY 1 ORDER BY 2 DESC LIMIT 20;
SELECT count_if(st__credtype_322L IS NULL) nulos, count_if(trim(st__credtype_322L) = '') vazias,
       count_if(upper(st__credtype_322L) IN ('NULL','N/A','NA','-','A55475B1')) sent FROM workspace.tcc_gold.base_features;

-- nulos por bloco
SELECT particao, periodo, count(*) n,
       round(avg(CASE WHEN st__credamount_770A IS NULL THEN 1.0 ELSE 0 END)*100,3) pn_cred, round(avg(CASE WHEN st__annuity_780A IS NULL THEN 1.0 ELSE 0 END)*100,3) pn_ann,
       round(avg(CASE WHEN st__pmtnum_254L IS NULL THEN 1.0 ELSE 0 END)*100,3) pn_pmt, round(avg(CASE WHEN st__eir_270L IS NULL THEN 1.0 ELSE 0 END)*100,3) pn_eir,
       round(avg(CASE WHEN st__credtype_322L IS NULL THEN 1.0 ELSE 0 END)*100,3) pn_ctype, percentile_approx(st__eir_270L,0.5) med_eir, percentile_approx(st__credamount_770A,0.5) med_cred
FROM workspace.tcc_gold.base_features GROUP BY 1,2 ORDER BY 1,2;

-- eir zero/nulo por credtype e por período
SELECT st__credtype_322L t, count(*) n, count_if(st__eir_270L IS NULL) eir_nulo, count_if(st__eir_270L = 0) eir_zero, count_if(st__eir_270L > 0) eir_pos,
       count_if(st__pmtnum_254L IS NULL) pmt_nulo, round(avg(CASE WHEN st__eir_270L IS NULL THEN target END)*100,3) taxa_eir_nulo,
       round(avg(CASE WHEN st__eir_270L = 0 THEN target END)*100,3) taxa_eir_zero, round(avg(CASE WHEN st__eir_270L > 0 THEN target END)*100,3) taxa_eir_pos
FROM workspace.tcc_gold.base_features GROUP BY 1 ORDER BY 2 DESC;

SELECT periodo, round(avg(CASE WHEN st__eir_270L = 0 THEN 1.0 ELSE 0 END)*100,2) pct_eir_zero, round(avg(CASE WHEN st__eir_270L IS NULL THEN 1.0 ELSE 0 END)*100,2) pct_eir_nulo,
       round(avg(CASE WHEN st__credtype_322L='REL' THEN 1.0 ELSE 0 END)*100,2) pct_rel, round(avg(CASE WHEN st__credtype_322L='CAL' THEN 1.0 ELSE 0 END)*100,2) pct_cal
FROM workspace.tcc_gold.base_features GROUP BY 1 ORDER BY 1;

SELECT st__credtype_322L t, count(*) n,
       percentile_approx(abs(st__credamount_770A/st__pmtnum_254L - st__annuity_780A)/st__annuity_780A, 0.5) mederr_sem_juros,
       percentile_approx(st__annuity_780A*st__pmtnum_254L/st__credamount_770A, array(0.1,0.5,0.9)) razao_total
FROM workspace.tcc_gold.base_features WHERE st__eir_270L = 0 AND st__pmtnum_254L > 0 GROUP BY 1 ORDER BY 2 DESC;

-- teste eir anual x mensal
WITH b AS (
  SELECT st__credamount_770A c, st__annuity_780A a, st__pmtnum_254L n, st__eir_270L r, st__credtype_322L t
  FROM workspace.tcc_gold.base_features
  WHERE st__credamount_770A > 0 AND st__annuity_780A > 0 AND st__pmtnum_254L > 0 AND st__eir_270L > 0
), p AS (
  SELECT t, a,
    c * (r/12) / (1 - power(1 + r/12, -n)) pmt_mensal,
    c * r / (1 - power(1 + r, -n)) pmt_anual,
    c / n pmt_sem_juros
  FROM b
)
SELECT coalesce(t,'(todos)') credtype, count(*) n,
  percentile_approx(abs(pmt_mensal - a)/a, 0.5) mederr_eir_anual_div12,
  percentile_approx(abs(pmt_anual - a)/a, 0.5) mederr_eir_mensal,
  percentile_approx(abs(pmt_sem_juros - a)/a, 0.5) mederr_sem_juros,
  round(avg(CASE WHEN abs(pmt_mensal - a)/a < 0.05 THEN 1.0 ELSE 0 END)*100,2) pct_ok5_anual,
  round(avg(CASE WHEN abs(pmt_anual - a)/a < 0.05 THEN 1.0 ELSE 0 END)*100,2) pct_ok5_mensal,
  percentile_approx((pmt_mensal - a)/a, 0.5) med_vies_anual,
  percentile_approx((pmt_anual - a)/a, 0.5) med_vies_mensal
FROM p GROUP BY ROLLUP(t) ORDER BY n DESC;
-- nota: o ROLLUP devolve uma linha extra "(todos)" com n = 1, que é o grupo credtype nulo (coalesce); a linha total é a de n = 905.145.

-- CAL: erro por prazo
WITH b AS (SELECT st__pmtnum_254L n,
  abs(st__credamount_770A*(st__eir_270L/12)/(1-power(1+st__eir_270L/12,-st__pmtnum_254L)) - st__annuity_780A)/st__annuity_780A e,
  (st__credamount_770A*(st__eir_270L/12)/(1-power(1+st__eir_270L/12,-st__pmtnum_254L)) - st__annuity_780A)/st__annuity_780A v
  FROM workspace.tcc_gold.base_features WHERE st__credtype_322L='CAL' AND st__eir_270L>0 AND st__pmtnum_254L>0)
SELECT n, count(*) qtd, percentile_approx(e,0.5) mederr, percentile_approx(v,0.5) medvies FROM b GROUP BY 1 HAVING count(*) > 5000 ORDER BY 2 DESC LIMIT 8;
```
