-- Régua de ratings (classification) gerada por ModelSegmenter · 11 faixas
-- método: quantil · coluna de score 'score' na escala 0–1000 (1000 × (1 − score cru); 1000 = melhor)
-- convenção de borda: (lo, hi] — score > lo AND score <= hi (valor no limite fica na faixa de BAIXO)
-- score NULL ⇒ rating NULL (ELSE)
SELECT
  *,
  CASE
    WHEN score > 996.1420416549726 THEN 'A'  -- n=68139 · valor previsto 0.001482
    WHEN score > 994.0239433917665 AND score <= 996.1420416549726 THEN 'B'  -- n=68139 · valor previsto 0.003053
    WHEN score > 991.6827546920125 AND score <= 994.0239433917665 THEN 'C'  -- n=68139 · valor previsto 0.004902
    WHEN score > 988.9202993847035 AND score <= 991.6827546920125 THEN 'D'  -- n=68139 · valor previsto 0.007793
    WHEN score > 985.6379164705891 AND score <= 988.9202993847035 THEN 'E'  -- n=68137 · valor previsto 0.010039
    WHEN score > 981.22367178894 AND score <= 985.6379164705891 THEN 'F'  -- n=68140 · valor previsto 0.015791
    WHEN score > 975.4762557817045 AND score <= 981.22367178894 THEN 'G'  -- n=68139 · valor previsto 0.020620
    WHEN score > 967.1297836956379 AND score <= 975.4762557817045 THEN 'H'  -- n=68139 · valor previsto 0.030599
    WHEN score > 953.30687959565 AND score <= 967.1297836956379 THEN 'I'  -- n=68139 · valor previsto 0.044747
    WHEN score > 923.8867905656438 AND score <= 953.30687959565 THEN 'J'  -- n=68139 · valor previsto 0.067847
    WHEN score <= 923.8867905656438 THEN 'K'  -- n=68139 · valor previsto 0.132582
    ELSE NULL
  END AS rating
FROM base;