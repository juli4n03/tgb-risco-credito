-- Régua de ratings (classification) gerada por ModelSegmenter · 11 faixas
-- método: quantil · coluna de score 'score' na escala 0–1000 (1000 × (1 − score cru); 1000 = melhor)
-- convenção de borda: (lo, hi] — score > lo AND score <= hi (valor no limite fica na faixa de BAIXO)
-- score NULL ⇒ rating NULL (ELSE)
SELECT
  *,
  CASE
    WHEN score > 995.5579570267412 THEN 'A'  -- n=9378 · valor previsto 0.002133
    WHEN score > 993.4949151000772 AND score <= 995.5579570267412 THEN 'B'  -- n=9375 · valor previsto 0.003413
    WHEN score > 989.0213994134879 AND score <= 993.4949151000772 THEN 'C'  -- n=18756 · valor previsto 0.006398
    WHEN score > 986.1836090973047 AND score <= 989.0213994134879 THEN 'D'  -- n=9378 · valor previsto 0.009704
    WHEN score > 982.7072036633821 AND score <= 986.1836090973047 THEN 'E'  -- n=9377 · valor previsto 0.015677
    WHEN score > 978.2264917362447 AND score <= 982.7072036633821 THEN 'F'  -- n=9373 · valor previsto 0.017390
    WHEN score > 972.4666249287205 AND score <= 978.2264917362447 THEN 'G'  -- n=9381 · valor previsto 0.023452
    WHEN score > 964.307375774478 AND score <= 972.4666249287205 THEN 'H'  -- n=9378 · valor previsto 0.032843
    WHEN score > 950.4315134663589 AND score <= 964.307375774478 THEN 'I'  -- n=9377 · valor previsto 0.050976
    WHEN score > 921.1172777701006 AND score <= 950.4315134663589 THEN 'J'  -- n=9377 · valor previsto 0.071665
    WHEN score <= 921.1172777701006 THEN 'K'  -- n=9378 · valor previsto 0.132438
    ELSE NULL
  END AS rating
FROM base;