-- Régua de segmentação (classification) gerada por TreeSegmenter
SELECT
  *,
  CASE
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ap__cancelreason_3545846M__n_p94_109_143 IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | ap__cancelreason_3545846M__n_p94_109_143: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 <= 0.5) AND (st__pmtnum_254L <= 17.0) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | ap__cancelreason_3545846M__n_p94_109_143: (-inf, 0.5] | st__pmtnum_254L: (-inf, 17]'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 <= 0.5) AND (st__pmtnum_254L > 17.0) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | ap__cancelreason_3545846M__n_p94_109_143: (-inf, 0.5] | st__pmtnum_254L: (17, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 <= 0.5) AND st__pmtnum_254L IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | ap__cancelreason_3545846M__n_p94_109_143: (-inf, 0.5] | st__pmtnum_254L: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 > 0.5) AND (st__numinstpaidearly3d_3546850L > 8.5) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | ap__cancelreason_3545846M__n_p94_109_143: (0.5, inf] | st__numinstpaidearly3d_3546850L: (8.5, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 > 0.5) AND ((st__numinstpaidearly3d_3546850L <= 8.5) OR st__numinstpaidearly3d_3546850L IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (-inf, 0.5] | ap__cancelreason_3545846M__n_p94_109_143: (0.5, inf] | st__numinstpaidearly3d_3546850L: (-inf, 8.5]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND (ba2__pmts_dpd_303P__media <= 6.861045598983765) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (faltante) | ba2__pmts_dpd_303P__media: (-inf, 6.861]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND ba2__pmts_dpd_303P__media IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (faltante) | ba2__pmts_dpd_303P__media: (faltante)'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND (ba2__pmts_dpd_303P__media > 6.861045598983765) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (faltante) | ba2__pmts_dpd_303P__media: (6.861, inf]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 2.464285731315613) AND (cb__days120_123L <= 2.5) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (-inf, 2.464] | cb__days120_123L: (-inf, 2.5]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 2.464285731315613) AND ((cb__days120_123L > 2.5) OR cb__days120_123L IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (-inf, 2.464] | cb__days120_123L: (2.5, inf]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 2.464285731315613) AND (ba__financialinstitution_591M__n_p150_136_157 > 0.5) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (2.464, inf] | ba__financialinstitution_591M__n_p150_136_157: (0.5, inf]'
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 2.464285731315613) AND ((ba__financialinstitution_591M__n_p150_136_157 <= 0.5) OR ba__financialinstitution_591M__n_p150_136_157 IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (faltante) | ba__dpdmax_139P__media: (2.464, inf] | ba__financialinstitution_591M__n_p150_136_157: (-inf, 0.5]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde > 1033.5) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (-inf, 7.449] | st__firstclxcampaign_1125D__dias_desde: (1034, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde <= 1033.5) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (-inf, 7.449] | st__firstclxcampaign_1125D__dias_desde: (-inf, 1034]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND st__firstclxcampaign_1125D__dias_desde IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (-inf, 7.449] | st__firstclxcampaign_1125D__dias_desde: (faltante)'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND (st__maxdpdlast12m_727P <= 12.5) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (7.449, inf] | st__maxdpdlast12m_727P: (-inf, 12.5]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND ((st__maxdpdlast12m_727P > 12.5) OR st__maxdpdlast12m_727P IS NULL) THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (7.449, inf] | st__maxdpdlast12m_727P: (12.5, inf]'
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND ap__maxdpdtolerance_577P__media IS NULL THEN 'st__avgdpdtolclosure24_3658938P: (0.5, inf] | ap__maxdpdtolerance_577P__media: (faltante)'
    ELSE NULL
  END AS segmento,
  CASE
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ap__cancelreason_3545846M__n_p94_109_143 IS NULL THEN 1
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 <= 0.5) AND (st__pmtnum_254L <= 17.0) THEN 2
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 <= 0.5) AND (st__pmtnum_254L > 17.0) THEN 3
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 <= 0.5) AND st__pmtnum_254L IS NULL THEN 4
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 > 0.5) AND (st__numinstpaidearly3d_3546850L > 8.5) THEN 5
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 > 0.5) AND ((st__numinstpaidearly3d_3546850L <= 8.5) OR st__numinstpaidearly3d_3546850L IS NULL) THEN 6
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND (ba2__pmts_dpd_303P__media <= 6.861045598983765) THEN 7
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND ba2__pmts_dpd_303P__media IS NULL THEN 8
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND (ba2__pmts_dpd_303P__media > 6.861045598983765) THEN 9
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 2.464285731315613) AND (cb__days120_123L <= 2.5) THEN 10
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 2.464285731315613) AND ((cb__days120_123L > 2.5) OR cb__days120_123L IS NULL) THEN 11
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 2.464285731315613) AND (ba__financialinstitution_591M__n_p150_136_157 > 0.5) THEN 12
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 2.464285731315613) AND ((ba__financialinstitution_591M__n_p150_136_157 <= 0.5) OR ba__financialinstitution_591M__n_p150_136_157 IS NULL) THEN 13
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde > 1033.5) THEN 14
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde <= 1033.5) THEN 15
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND st__firstclxcampaign_1125D__dias_desde IS NULL THEN 16
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND (st__maxdpdlast12m_727P <= 12.5) THEN 17
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND ((st__maxdpdlast12m_727P > 12.5) OR st__maxdpdlast12m_727P IS NULL) THEN 18
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND ap__maxdpdtolerance_577P__media IS NULL THEN 19
    ELSE NULL
  END AS folha,
  CASE
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND ap__cancelreason_3545846M__n_p94_109_143 IS NULL THEN 0.0
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 <= 0.5) AND (st__pmtnum_254L <= 17.0) THEN 0.008756
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 <= 0.5) AND (st__pmtnum_254L > 17.0) THEN 0.018371
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 <= 0.5) AND st__pmtnum_254L IS NULL THEN 0.028396
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 > 0.5) AND (st__numinstpaidearly3d_3546850L > 8.5) THEN 0.020535
    WHEN (st__avgdpdtolclosure24_3658938P <= 0.5) AND (ap__cancelreason_3545846M__n_p94_109_143 > 0.5) AND ((st__numinstpaidearly3d_3546850L <= 8.5) OR st__numinstpaidearly3d_3546850L IS NULL) THEN 0.047228
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND (ba2__pmts_dpd_303P__media <= 6.861045598983765) THEN 0.005029
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND ba2__pmts_dpd_303P__media IS NULL THEN 0.032584
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND ba__dpdmax_139P__media IS NULL AND (ba2__pmts_dpd_303P__media > 6.861045598983765) THEN 0.057966
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 2.464285731315613) AND (cb__days120_123L <= 2.5) THEN 0.013983
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media <= 2.464285731315613) AND ((cb__days120_123L > 2.5) OR cb__days120_123L IS NULL) THEN 0.040502
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 2.464285731315613) AND (ba__financialinstitution_591M__n_p150_136_157 > 0.5) THEN 0.023817
    WHEN st__avgdpdtolclosure24_3658938P IS NULL AND (ba__dpdmax_139P__media > 2.464285731315613) AND ((ba__financialinstitution_591M__n_p150_136_157 <= 0.5) OR ba__financialinstitution_591M__n_p150_136_157 IS NULL) THEN 0.079223
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde > 1033.5) THEN 0.030247
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND (st__firstclxcampaign_1125D__dias_desde <= 1033.5) THEN 0.041681
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media <= 7.449495077133179) AND st__firstclxcampaign_1125D__dias_desde IS NULL THEN 0.062612
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND (st__maxdpdlast12m_727P <= 12.5) THEN 0.080444
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND (ap__maxdpdtolerance_577P__media > 7.449495077133179) AND ((st__maxdpdlast12m_727P > 12.5) OR st__maxdpdlast12m_727P IS NULL) THEN 0.139112
    WHEN (st__avgdpdtolclosure24_3658938P > 0.5) AND ap__maxdpdtolerance_577P__media IS NULL THEN 0.133803
    ELSE NULL
  END AS valor_previsto
FROM base;