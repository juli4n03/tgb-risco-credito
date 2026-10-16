# Decisão — variáveis sensíveis no scorecard (sexo e idade)

**Data:** 16/10/2026 · **Status:** sexo **mantido por ora**; idade mantida.
Análise completa, com tabelas geradas dos dados: seção "Variáveis sensíveis: sexo e idade" de
[`documentacao/fase_3/fase3_relatorio.html`](../documentacao/fase_3/fase3_relatorio.html).

## Números (DES, binning ótimo)

| Variável | IV | PSI 2019-S1×S2 | Scorecard | Boostings (posição na importância, de 150) |
|---|---|---|---|---|
| `pe__sex_738L` (sexo) | 0,038 | 0,0005 | β = −1,081, p < 0,0001, VIF 1,10 | **não usa** (fora das 150 de maior IV) |
| `pe__birth_259D__dias_desde` (idade) | 0,099 | 0,0052 | β = −0,684, p < 0,0001, VIF 1,94 | XGB mono #3, XGB #6, LightGBM #2, CatBoost #2, EBM #2 |

- Sexo: taxa de maus 2,63% (F, 467 mil casos) contra 3,85% (M, 282 mil).
- Idade: taxa de maus cai de forma monotônica, de 5,57% (até 24 anos) para 1,79% (mais de 63); restrição monotônica −1 nos boostings.

## Sexo

**Problema.** Não é causa de risco: é atalho para renda, ocupação e produto. Duas pessoas com o mesmo perfil
financeiro recebem escores diferentes só pelo sexo, o que é discriminação direta (aqui a favor das mulheres).

- Lei 12.414/2011 (Cadastro Positivo), art. 3º, §3º: proíbe anotar informações sensíveis, entre elas o sexo, em bancos de dados de crédito.
- LGPD: princípio da não discriminação (art. 6º, IX) e revisão de decisões automatizadas (art. 20).
- Referências externas: ECOA (EUA) proíbe o uso de sexo; o AI Act (UE) classifica o scoring de crédito como alto risco.

**Decisão.** Mantida por ora: o TCC compara metodologias sobre base pública, e a variável fica visível e documentada.
Para uso real ou para o texto final, reajustar sem ela e reportar o efeito.

**Como reajustar (≈ 1h30).** Só o scorecard muda: os boostings não usam a variável.

1. Criar em `tcc_config.py` uma lista de variáveis excluídas por política e aplicá-la no funil do `08_binning_selecao`
   (saída registrada em `funil_selecao` com o motivo).
2. Rodar `08_binning_selecao` → `09_modelos` → `10_avaliacao` (≈ 77 min de serverless pelos tempos medidos).
   Os modelos adicionais não precisam rodar de novo.
3. Comparar com os números atuais (`documentacao/fase_3/dados_fase3.json`) e documentar a diferença de Gini no holdout.

Observação: a eliminação para trás pode trocar outra variável além do sexo. A queda esperada é pequena (IV 0,038),
mas só a execução mede.

## Idade

**Fica.** O risco é monotônico, tem leitura econômica (estabilidade, histórico, fase da carreira) e a variável é usual em scorecards.

- **Idosos:** o Estatuto da Pessoa Idosa (Lei 10.741/2003, art. 96) pune dificultar o acesso a operações bancárias por idade.
  Aqui a idade alta **melhora** o escore (WoE +0,558 no último bin), e a restrição monotônica impede o contrário nos boostings.
- **Jovens:** são penalizados (WoE −0,617 no primeiro bin); isso reflete risco observado e histórico curto, e está declarado como limitação.
