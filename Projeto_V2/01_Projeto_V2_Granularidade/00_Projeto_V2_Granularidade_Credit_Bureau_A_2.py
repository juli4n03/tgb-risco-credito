# Databricks notebook source
# MAGIC %md
# MAGIC # Granularidade — Credit Bureau A 2
# MAGIC
# MAGIC Nivel 2 (dois estagios). Maior tabela do projeto: 188,3 mi de linhas em 11 arquivos.
# MAGIC Sem coluna de data na origem, portanto sem janelas.
# MAGIC
# MAGIC Toda a logica de agregacao vive em `00_Lib/00_Lib_Agregacoes`. Este notebook so
# MAGIC declara qual tabela processar — prefixo, caminho de origem, destino e ancora
# MAGIC temporal saem de `CONFIG_TABELAS`, o que elimina a classe de erro em que um
# MAGIC notebook rotulava suas colunas com o prefixo de outra tabela.
# MAGIC
# MAGIC O notebook e executavel de ponta a ponta, sem dependencia de ordem manual de celulas.

# COMMAND ----------

# MAGIC %run ../00_Lib/00_Lib_Agregacoes

# COMMAND ----------

CHAVE = "credit_bureau_a_2"

config = CONFIG_TABELAS[CHAVE]
print(f"Tabela      : {CHAVE}")
print(f"Nivel       : {config['nivel']}")
print(f"Prefixo     : {config['prefixo']}")
print(f"Ancora      : {config['data_ancora']}")
print(f"Origem      : {config['origem']}")
print(f"Destino     : {config['saida']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Processamento

# COMMAND ----------

resultado = processar_tabela(spark, CHAVE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validacao
# MAGIC
# MAGIC Checagens minimas antes de liberar a tabela para a etapa 02:
# MAGIC uma linha por `case_id` e nenhuma coluna duplicada.

# COMMAND ----------

total_linhas = resultado.count()
total_case_id = resultado.select("case_id").distinct().count()

print(f"Linhas            : {total_linhas}")
print(f"case_id distintos : {total_case_id}")
print(f"Colunas           : {len(resultado.columns)}")

assert total_linhas == total_case_id, (
    f"Granularidade quebrada: {total_linhas} linhas para {total_case_id} case_id"
)

duplicadas = [c for c in resultado.columns if resultado.columns.count(c) > 1]
assert not duplicadas, f"Colunas duplicadas: {set(duplicadas)}"

print("\nOK - uma linha por case_id, sem colunas duplicadas.")

# COMMAND ----------

display(resultado.limit(10))
