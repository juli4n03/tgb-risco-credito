-- Régua de segmentação (classification) gerada por TreeSegmenter
SELECT
  *,
  CASE
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L <= 20.5) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (-inf, 0.5] | st__pmtnum_254L: (-inf, 20.5]'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L > 20.5) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (-inf, 0.5] | st__pmtnum_254L: (20.5, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND st__pmtnum_254L IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (-inf, 0.5] | st__pmtnum_254L: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND (pe__birth_259D__dias_desde > 22647.5) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (0.5, inf] | pe__birth_259D__dias_desde: (2.265e+04, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND ((pe__birth_259D__dias_desde <= 22647.5) OR pe__birth_259D__dias_desde IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (0.5, inf] | pe__birth_259D__dias_desde: (-inf, 2.265e+04]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND (pe__birth_259D__dias_desde > 20257.5) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (faltante) | pe__birth_259D__dias_desde: (2.026e+04, inf]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND ((pe__birth_259D__dias_desde <= 20257.5) OR pe__birth_259D__dias_desde IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (faltante) | pe__birth_259D__dias_desde: (-inf, 2.026e+04]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 15.900000095367432) AND (ba__dateofcredstart_739D__dias_desde_antigo > 337.5) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (-inf, 15.9] | ba__dateofcredstart_739D__dias_desde_antigo: (337.5, inf]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 15.900000095367432) AND ((ba__dateofcredstart_739D__dias_desde_antigo <= 337.5) OR ba__dateofcredstart_739D__dias_desde_antigo IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (-inf, 15.9] | ba__dateofcredstart_739D__dias_desde_antigo: (-inf, 337.5]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 15.900000095367432) AND (pe__birth_259D__dias_desde > 14480.0) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (15.9, inf] | pe__birth_259D__dias_desde: (1.448e+04, inf]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 15.900000095367432) AND ((pe__birth_259D__dias_desde <= 14480.0) OR pe__birth_259D__dias_desde IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (15.9, inf] | pe__birth_259D__dias_desde: (-inf, 1.448e+04]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 8.816666603088379) AND (ba__dpdmax_139P__media <= 25.449999809265137) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (-inf, 8.817] | ba__dpdmax_139P__media: (-inf, 25.45]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 8.816666603088379) AND ba__dpdmax_139P__media IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (-inf, 8.817] | ba__dpdmax_139P__media: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 8.816666603088379) AND (ba__dpdmax_139P__media > 25.449999809265137) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (-inf, 8.817] | ba__dpdmax_139P__media: (25.45, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 8.816666603088379) AND (ba__dpdmax_139P__media <= 17.633333206176758) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (8.817, inf] | ba__dpdmax_139P__media: (-inf, 17.63]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 8.816666603088379) AND ba__dpdmax_139P__media IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (8.817, inf] | ba__dpdmax_139P__media: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 8.816666603088379) AND (ba__dpdmax_139P__media > 17.633333206176758) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (8.817, inf] | ba__dpdmax_139P__media: (17.63, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND ap__maxdpdtolerance_577P__media IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (faltante)'
    ELSE NULL
  END AS segmento,
  CASE
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L <= 20.5) THEN 1
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L > 20.5) THEN 2
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND st__pmtnum_254L IS NULL THEN 3
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND (pe__birth_259D__dias_desde > 22647.5) THEN 4
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND ((pe__birth_259D__dias_desde <= 22647.5) OR pe__birth_259D__dias_desde IS NULL) THEN 5
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND (pe__birth_259D__dias_desde > 20257.5) THEN 6
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND ((pe__birth_259D__dias_desde <= 20257.5) OR pe__birth_259D__dias_desde IS NULL) THEN 7
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 15.900000095367432) AND (ba__dateofcredstart_739D__dias_desde_antigo > 337.5) THEN 8
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 15.900000095367432) AND ((ba__dateofcredstart_739D__dias_desde_antigo <= 337.5) OR ba__dateofcredstart_739D__dias_desde_antigo IS NULL) THEN 9
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 15.900000095367432) AND (pe__birth_259D__dias_desde > 14480.0) THEN 10
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 15.900000095367432) AND ((pe__birth_259D__dias_desde <= 14480.0) OR pe__birth_259D__dias_desde IS NULL) THEN 11
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 8.816666603088379) AND (ba__dpdmax_139P__media <= 25.449999809265137) THEN 12
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 8.816666603088379) AND ba__dpdmax_139P__media IS NULL THEN 13
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 8.816666603088379) AND (ba__dpdmax_139P__media > 25.449999809265137) THEN 14
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 8.816666603088379) AND (ba__dpdmax_139P__media <= 17.633333206176758) THEN 15
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 8.816666603088379) AND ba__dpdmax_139P__media IS NULL THEN 16
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 8.816666603088379) AND (ba__dpdmax_139P__media > 17.633333206176758) THEN 17
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND ap__maxdpdtolerance_577P__media IS NULL THEN 18
    ELSE NULL
  END AS folha,
  CASE
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L <= 20.5) THEN 0.009343
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L > 20.5) THEN 0.020793
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND st__pmtnum_254L IS NULL THEN 0.033557
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND (pe__birth_259D__dias_desde > 22647.5) THEN 0.01049
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND ((pe__birth_259D__dias_desde <= 22647.5) OR pe__birth_259D__dias_desde IS NULL) THEN 0.044748
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND (pe__birth_259D__dias_desde > 20257.5) THEN 0.011367
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND ((pe__birth_259D__dias_desde <= 20257.5) OR pe__birth_259D__dias_desde IS NULL) THEN 0.041749
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 15.900000095367432) AND (ba__dateofcredstart_739D__dias_desde_antigo > 337.5) THEN 0.015586
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 15.900000095367432) AND ((ba__dateofcredstart_739D__dias_desde_antigo <= 337.5) OR ba__dateofcredstart_739D__dias_desde_antigo IS NULL) THEN 0.035636
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 15.900000095367432) AND (pe__birth_259D__dias_desde > 14480.0) THEN 0.049763
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 15.900000095367432) AND ((pe__birth_259D__dias_desde <= 14480.0) OR pe__birth_259D__dias_desde IS NULL) THEN 0.126817
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 8.816666603088379) AND (ba__dpdmax_139P__media <= 25.449999809265137) THEN 0.042846
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 8.816666603088379) AND ba__dpdmax_139P__media IS NULL THEN 0.061555
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 8.816666603088379) AND (ba__dpdmax_139P__media > 25.449999809265137) THEN 0.112532
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 8.816666603088379) AND (ba__dpdmax_139P__media <= 17.633333206176758) THEN 0.083185
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 8.816666603088379) AND ba__dpdmax_139P__media IS NULL THEN 0.12362
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 8.816666603088379) AND (ba__dpdmax_139P__media > 17.633333206176758) THEN 0.166255
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND ap__maxdpdtolerance_577P__media IS NULL THEN 0.1
    ELSE NULL
  END AS valor_previsto
FROM base;