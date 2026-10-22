-- Régua de ratings (classification) gerada por ModelSegmenter · 11 faixas
-- método: quantil · coluna de score 'score' na escala 0–1000 (1000 × (1 − score cru); 1000 = melhor)
-- convenção de borda: (lo, hi] — score > lo AND score <= hi (valor no limite fica na faixa de BAIXO)
-- score NULL ⇒ rating NULL (ELSE)
SELECT
  *,
  CASE
    WHEN score > 995.9479856295799 THEN 'A'  -- n=68139 · valor previsto 0.001644
    WHEN score > 993.8083300661473 AND score <= 995.9479856295799 THEN 'B'  -- n=68139 · valor previsto 0.003346
    WHEN score > 991.4657467334613 AND score <= 993.8083300661473 THEN 'C'  -- n=68139 · valor previsto 0.005342
    WHEN score > 988.745344020451 AND score <= 991.4657467334613 THEN 'D'  -- n=68139 · valor previsto 0.007808
    WHEN score > 985.3434998696414 AND score <= 988.745344020451 THEN 'E'  -- n=68139 · valor previsto 0.010860
    WHEN score > 981.021132440551 AND score <= 985.3434998696414 THEN 'F'  -- n=68138 · valor previsto 0.015689
    WHEN score > 975.2525692407288 AND score <= 981.021132440551 THEN 'G'  -- n=68139 · valor previsto 0.021221
    WHEN score > 966.9902133952661 AND score <= 975.2525692407288 THEN 'H'  -- n=68139 · valor previsto 0.029836
    WHEN score > 953.5215098697704 AND score <= 966.9902133952661 THEN 'I'  -- n=68139 · valor previsto 0.045158
    WHEN score > 924.5114004906807 AND score <= 953.5215098697704 THEN 'J'  -- n=68139 · valor previsto 0.068492
    WHEN score <= 924.5114004906807 THEN 'K'  -- n=68139 · valor previsto 0.130058
    ELSE NULL
  END AS rating
FROM base;