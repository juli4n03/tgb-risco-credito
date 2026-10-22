# PR #1 — Mapa do pipeline, passo a passo e recomendações de melhoria

> Descrição do PR #1 do antigo repositório `juli4n03/tcc-risco-credito`, apagado do GitHub em 2026-10-22.
> O código do PR está preservado no histórico deste repositório: commit `be922c7`, mesclado em `f2d7332`
> (branch `docs/mapa-pipeline-recomendacoes`, criado e mesclado em 2026-10-15, sem comentários).
> Os arquivos citados abaixo, que ficavam na raiz do repositório antigo, agora estão em `v1/`.

## Resumo

Documentação completa do que o pipeline do TCC faz hoje, montada a partir da leitura do código, das saídas dos notebooks e de `reports/`, sem reexecutar o pipeline.

- **`TCC_Pipeline_Mapa.excalidraw`**: diagrama da linhagem (fontes Kaggle → etapas 01–09 → resultados), com scripts finais × exploratórios, artefatos de dados e problemas sinalizados.
- **`TCC_Pipeline_Passo_a_Passo.html`**: página autocontida com o passo a passo de cada etapa (entradas, lógica, parâmetros, saídas, resultados) e alertas por severidade.
- **`TCC_Recomendacoes_Melhorias.md`**: 72 problemas (ENG-01…35, DS-01…37) com evidência `arquivo:linha`, correção proposta, arquitetura-alvo no Databricks e roteiro em fases.
- **`README.md`**: nova seção com o diagnóstico atual e os próximos passos.

## Destaques do diagnóstico

- O pipeline não roda do zero: vários artefatos intermediários não têm produtor ativo (ENG-01, ENG-02).
- Bug no join 4 descarta as features de `person` (ENG-03).
- Base com mais de uma linha por `case_id`, split por linha, vazamento temporal e ausência de OOT (DS-01 a DS-04).
