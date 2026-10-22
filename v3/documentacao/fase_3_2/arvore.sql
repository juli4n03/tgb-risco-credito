-- Régua de segmentação (classification) gerada por TreeSegmenter
SELECT
  *,
  CASE
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L <= 17.0) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (-inf, 0.5] | st__pmtnum_254L: (-inf, 17]'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L > 17.0) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (-inf, 0.5] | st__pmtnum_254L: (17, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND st__pmtnum_254L IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (-inf, 0.5] | st__pmtnum_254L: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND (st__numinstpaidearly3d_3546850L > 13.5) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (0.5, inf] | st__numinstpaidearly3d_3546850L: (13.5, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND ((st__numinstpaidearly3d_3546850L <= 13.5) OR st__numinstpaidearly3d_3546850L IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | st__numrejects9m_859L: (0.5, inf] | st__numinstpaidearly3d_3546850L: (-inf, 13.5]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__max IS NULL AND (pe__birth_259D__dias_desde > 20182.5) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__max: (faltante) | pe__birth_259D__dias_desde: (2.018e+04, inf]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__max IS NULL AND ((pe__birth_259D__dias_desde <= 20182.5) OR pe__birth_259D__dias_desde IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__max: (faltante) | pe__birth_259D__dias_desde: (-inf, 2.018e+04]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max <= 2.5) AND (cb__days120_123L <= 2.5) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__max: (-inf, 2.5] | cb__days120_123L: (-inf, 2.5]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max <= 2.5) AND ((cb__days120_123L > 2.5) OR cb__days120_123L IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__max: (-inf, 2.5] | cb__days120_123L: (2.5, inf]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max > 2.5) AND (ba__totalamount_996A__media > 66480.1015625) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__max: (2.5, inf] | ba__totalamount_996A__media: (6.648e+04, inf]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max > 2.5) AND (ba__totalamount_996A__media <= 66480.1015625) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__max: (2.5, inf] | ba__totalamount_996A__media: (-inf, 6.648e+04]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max > 2.5) AND ba__totalamount_996A__media IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__max: (2.5, inf] | ba__totalamount_996A__media: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde > 1033.5) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (-inf, 7.449] | st__firstclxcampaign_1125D__dias_desde: (1034, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde <= 1033.5) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (-inf, 7.449] | st__firstclxcampaign_1125D__dias_desde: (-inf, 1034]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND st__firstclxcampaign_1125D__dias_desde IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (-inf, 7.449] | st__firstclxcampaign_1125D__dias_desde: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND (ba__dpdmax_139P__max <= 8.5) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (7.449, inf] | ba__dpdmax_139P__max: (-inf, 8.5]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND ba__dpdmax_139P__max IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (7.449, inf] | ba__dpdmax_139P__max: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND (ba__dpdmax_139P__max > 8.5) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (7.449, inf] | ba__dpdmax_139P__max: (8.5, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND ap__maxdpdtolerance_577P__media IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (faltante)'
    ELSE NULL
  END AS segmento,
  CASE
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L <= 17.0) THEN 1
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L > 17.0) THEN 2
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND st__pmtnum_254L IS NULL THEN 3
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND (st__numinstpaidearly3d_3546850L > 13.5) THEN 4
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND ((st__numinstpaidearly3d_3546850L <= 13.5) OR st__numinstpaidearly3d_3546850L IS NULL) THEN 5
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__max IS NULL AND (pe__birth_259D__dias_desde > 20182.5) THEN 6
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__max IS NULL AND ((pe__birth_259D__dias_desde <= 20182.5) OR pe__birth_259D__dias_desde IS NULL) THEN 7
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max <= 2.5) AND (cb__days120_123L <= 2.5) THEN 8
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max <= 2.5) AND ((cb__days120_123L > 2.5) OR cb__days120_123L IS NULL) THEN 9
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max > 2.5) AND (ba__totalamount_996A__media > 66480.1015625) THEN 10
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max > 2.5) AND (ba__totalamount_996A__media <= 66480.1015625) THEN 11
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max > 2.5) AND ba__totalamount_996A__media IS NULL THEN 12
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde > 1033.5) THEN 13
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde <= 1033.5) THEN 14
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND st__firstclxcampaign_1125D__dias_desde IS NULL THEN 15
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND (ba__dpdmax_139P__max <= 8.5) THEN 16
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND ba__dpdmax_139P__max IS NULL THEN 17
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND (ba__dpdmax_139P__max > 8.5) THEN 18
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND ap__maxdpdtolerance_577P__media IS NULL THEN 19
    ELSE NULL
  END AS folha,
  CASE
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L <= 17.0) THEN 0.009864
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND (st__pmtnum_254L > 17.0) THEN 0.019511
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (st__numrejects9m_859L <= 0.5) AND st__pmtnum_254L IS NULL THEN 0.031177
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND (st__numinstpaidearly3d_3546850L > 13.5) THEN 0.022399
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ((st__numrejects9m_859L > 0.5) OR st__numrejects9m_859L IS NULL) AND ((st__numinstpaidearly3d_3546850L <= 13.5) OR st__numinstpaidearly3d_3546850L IS NULL) THEN 0.05404
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__max IS NULL AND (pe__birth_259D__dias_desde > 20182.5) THEN 0.012467
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__max IS NULL AND ((pe__birth_259D__dias_desde <= 20182.5) OR pe__birth_259D__dias_desde IS NULL) THEN 0.038804
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max <= 2.5) AND (cb__days120_123L <= 2.5) THEN 0.013896
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max <= 2.5) AND ((cb__days120_123L > 2.5) OR cb__days120_123L IS NULL) THEN 0.039911
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max > 2.5) AND (ba__totalamount_996A__media > 66480.1015625) THEN 0.029234
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max > 2.5) AND (ba__totalamount_996A__media <= 66480.1015625) THEN 0.078927
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__max > 2.5) AND ba__totalamount_996A__media IS NULL THEN 0.087883
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde > 1033.5) THEN 0.030247
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde <= 1033.5) THEN 0.041681
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND st__firstclxcampaign_1125D__dias_desde IS NULL THEN 0.062612
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND (ba__dpdmax_139P__max <= 8.5) THEN 0.076608
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND ba__dpdmax_139P__max IS NULL THEN 0.112512
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND (ba__dpdmax_139P__max > 8.5) THEN 0.131827
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND ap__maxdpdtolerance_577P__media IS NULL THEN 0.133803
    ELSE NULL
  END AS valor_previsto
FROM base;