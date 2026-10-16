-- Consultas dos datasets do dashboard (testadas via CLI antes de publicar).
-- No dashboard, o catálogo e o schema padrão vêm do bundle (workspace / tcc_relatorios).

-- ds_kpi
SELECT
  MAX(CASE WHEN modelo = 'scorecard' AND recorte = 'OOT' THEN gini END) AS gini_scorecard_oot,
  MAX(CASE WHEN modelo = 'xgboost_mono' AND recorte = 'OOT' THEN gini END) AS gini_xgboost_oot,
  MAX(CASE WHEN modelo = 'scorecard' AND recorte = 'OOT' THEN ks END) AS ks_scorecard_oot,
  MAX(CASE WHEN modelo = 'scorecard' AND recorte = 'OOT' THEN n END) AS casos_oot
FROM metricas_particao;

-- ds_particao
SELECT CASE modelo WHEN 'scorecard' THEN 'Scorecard (WoE)' WHEN 'xgboost_mono' THEN 'XGBoost monotônico' WHEN 'xgboost' THEN 'XGBoost sem restrição' WHEN 'lightgbm_mono' THEN 'LightGBM monotônico' WHEN 'catboost' THEN 'CatBoost' WHEN 'ebm' THEN 'EBM' ELSE modelo END AS modelo, recorte,
       n AS casos, bad_rate AS taxa_maus, auc, gini, gini_inf, gini_sup, ks
FROM metricas_particao ORDER BY modelo, recorte;

-- ds_semana
SELECT CASE modelo WHEN 'scorecard' THEN 'Scorecard (WoE)' WHEN 'xgboost_mono' THEN 'XGBoost monotônico' WHEN 'xgboost' THEN 'XGBoost sem restrição' WHEN 'lightgbm_mono' THEN 'LightGBM monotônico' WHEN 'catboost' THEN 'CatBoost' WHEN 'ebm' THEN 'EBM' ELSE modelo END AS modelo, WEEK_NUM AS semana, gini, n AS casos
FROM metricas_semana WHERE recorte = 'OOT' ORDER BY semana;

-- ds_safra
SELECT CASE modelo WHEN 'scorecard' THEN 'Scorecard (WoE)' WHEN 'xgboost_mono' THEN 'XGBoost monotônico' WHEN 'xgboost' THEN 'XGBoost sem restrição' WHEN 'lightgbm_mono' THEN 'LightGBM monotônico' WHEN 'catboost' THEN 'CatBoost' WHEN 'ebm' THEN 'EBM' ELSE modelo END AS modelo,
       to_date(concat(CAST(MONTH AS STRING), '01'), 'yyyyMMdd') AS safra, recorte, gini, ks, bad_rate AS taxa_maus
FROM metricas_safra WHERE recorte IN ('OOS', 'OOT_A', 'OOT_B') ORDER BY safra;

-- ds_faixas
SELECT faixa, recorte, casos, taxa_maus FROM faixas_score WHERE recorte IN ('DES', 'OOT_A', 'OOT_B') ORDER BY faixa, recorte;

-- ds_estabilidade
SELECT CASE modelo WHEN 'scorecard' THEN 'Scorecard (WoE)' WHEN 'xgboost_mono' THEN 'XGBoost monotônico' WHEN 'xgboost' THEN 'XGBoost sem restrição' WHEN 'lightgbm_mono' THEN 'LightGBM monotônico' WHEN 'catboost' THEN 'CatBoost' WHEN 'ebm' THEN 'EBM' ELSE modelo END AS modelo, recorte,
       media_gini, inclinacao, dp_residuos, metrica, semanas
FROM estabilidade_competicao ORDER BY recorte, modelo;

-- ds_csi
SELECT concat(feature, ' · ', recorte) AS variavel, csi FROM csi_variaveis ORDER BY csi DESC LIMIT 15;

-- ds_calibracao
SELECT decil, expected AS pd_media, actual AS taxa_observada
FROM calibracao_decis WHERE recorte = 'OOT' AND modelo = 'scorecard' ORDER BY decil;

-- ds_volumetria
SELECT to_date(concat(CAST(MONTH AS STRING), '01'), 'yyyyMMdd') AS safra, particao, casos, maus, taxa_maus
FROM volumetria_particao ORDER BY safra, particao;

-- ds_checagens
SELECT modelo, checagem, valor, CASE WHEN ok THEN 'ok' ELSE 'falha' END AS resultado FROM checagens_modelo ORDER BY modelo, checagem;
