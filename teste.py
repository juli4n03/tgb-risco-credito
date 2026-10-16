#.\.venv\Scripts\activate
from databricks.connect import DatabricksSession

spark = DatabricksSession.builder.getOrCreate()

# Cria dados de exemplo para testar o processamento 
dados = [
    ("Juliano", 6500.00), 
    ("Cliente_B", 4200.50),
    ("Cliente_C", 7800.00)
]
colunas = ["Nome", "Salario_Bruto"]

df = spark.createDataFrame(dados, colunas)

# Exibe o resultado do processamento
print("--- Processamento concluído no cluster ---")
df.show()