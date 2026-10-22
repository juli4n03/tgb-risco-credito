# -----------------------------------------
#
#                PACOTES e SPARK
#
# -----------------------------------------

import os
import glob
import gc
import json
import sys
import re
import pandas as pd
import logging
import numpy as np


from logging import Logger
from pprint import pprint
from math import log, sqrt, log2
from pathlib import Path, PosixPath
from itertools import combinations
from pyspark import SparkContext
from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.functions import col, when, lit, isnan, isnull
from pyspark.sql import types as T
from pyspark.ml.stat import Correlation, Summarizer
from pyspark.ml.feature import VectorAssembler, StandardScaler, Imputer
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml import Pipeline
from typing import Iterable, Optional, Tuple, Dict, List
from datetime import date, datetime
from pyspark.ml.stat import ChiSquareTest, KolmogorovSmirnovTest
from pyspark.ml.regression import GeneralizedLinearRegression, GBTRegressor, RandomForestRegressor
from optbinning import OptimalBinning

from pyspark.sql.types import ( # Para checagem de tipo da coluna
    StringType, IntegerType, LongType, FloatType, DoubleType,
    ShortType, ByteType, BooleanType, DecimalType, DateType, TimestampType
)
from tgb.config import BASE_CATEGORIZADA, BASE_FINAL, BASE_TRATADA, REPORTS_DIR



spark = SparkSession.builder \
    .appName("Engenharia_Analitycs") \
    .config("spark.driver.memory", "8g") \
    .config("spark.executor.memory", "8g") \
    .config("spark.sql.files.maxPartitionBytes", "128MB") \
    .config("spark.sql.shuffle.partitions", "200") \
    .config("spark.driver.maxResultSize", "8g") \
    .config("spark.network.timeout", "800s") \
    .config("spark.executor.heartbeatInterval", "60s") \
    .config("spark.driver.port", "50001") \
    .config("spark.driver.host", "localhost") \
    .config("spark.dynamicAllocation.enabled", "false") \
    .getOrCreate()

class Logger:
    def __init__(self, name):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        if not self.logger.handlers:
            self.logger.addHandler(handler)

    def info(self, message: str):
        self.logger.info(message)

    def warning(self, message: str):
        self.logger.warning(message)

    def error(self, message: str):
        self.logger.error(message)

# -----------------------------------------
#
#                FUNÇÕES
#
# -----------------------------------------


#                                                      
# Função para inferir tipo da coluna            
#                                                       

def split_columns_in_types(
    dataframe: DataFrame, colunas_chave: list[str] | None = ["case_id"]
) -> dict[str, list]:
    dc_resultado: dict[str, list] = {}
    lista_categoricas: list[str] = []
    lista_numericas: list[str] = []
    lista_datas: list[str] = []
    lista_outros: list[str] = []

    colunas_df = dataframe.columns
    if colunas_chave:
        colunas_df_sem_chave = list(set(colunas_df).difference(set(colunas_chave)))
        dataframe = dataframe.select(colunas_df_sem_chave)

    schema = dataframe.schema

    for entrada_schema in schema:
        if entrada_schema.dataType in [
            T.DateType(),
            T.DayTimeIntervalType(),
            T.YearMonthIntervalType(),
        ]:
            lista_datas.append(entrada_schema.name)
        elif entrada_schema.dataType in [
            T.DoubleType(),
            T.DecimalType(),
            T.FloatType(),
            T.FractionalType(),
        ]:
            lista_numericas.append(entrada_schema.name)
        elif entrada_schema.dataType in [
            T.CharType(255),
            T.BinaryType(),
            T.StringType(),
        ]:
            lista_categoricas.append(entrada_schema.name)
        else:
            lista_outros.append(entrada_schema.name)

    dc_resultado["categoricas"] = lista_categoricas
    dc_resultado["datas"] = lista_datas
    dc_resultado["numericas"] = lista_numericas
    dc_resultado["outros"] = lista_outros

    return dc_resultado

#
# Função para Validação de colunas
#

def validate_params(
    dataframe: DataFrame, logger: Logger, colunas_selecionadas: list[str] | None = None
) -> list[str]:
    lista_colunas_invalidas: list[str] = []
    colunas_elegiveis_analise = dataframe.columns

    if colunas_selecionadas:
        for coluna in colunas_selecionadas:
            if coluna not in colunas_elegiveis_analise:
                logger.info(f"Coluna inválida encontrada {coluna}")
                lista_colunas_invalidas.append(coluna)

        if len(lista_colunas_invalidas) > 0:
            if colunas_selecionadas == lista_colunas_invalidas:
                logger.error("Todas as colunas fornecidas são inválidas")
                logger.info("Prosseguindo com todas as colunas do dataframe")
            else:
                logger.info("Selecionando colunas válidas")
                colunas_elegiveis_analise = list(
                    set(colunas_elegiveis_analise).intersection(
                        set(colunas_selecionadas).difference(
                            set(lista_colunas_invalidas)
                        )
                    )
                )
    return colunas_elegiveis_analise

#
# Função para encontrar melhores intervalos e calcular WOE
#

def optimal_binning_uni_var(dataframe: DataFrame, logger: Logger, column_to_bin: str, target_column: str):
    step_df = dataframe.select(column_to_bin, target_column)
    x = np.array(step_df.select(column_to_bin).rdd.flatMap(lambda x: x).collect())
    y = np.array(step_df.select(target_column).rdd.flatMap(lambda x: x).collect())
    optb = OptimalBinning(name=column_to_bin, min_n_bins=2, max_n_bins=10, dtype='numerical', monotonic_trend='ascending', solver="cp")
    optb.fit(x, y)
    optb.transform(x, metric='woe')
    print( optb.binning_table.build() )
    print( optb.binning_table.analysis() )

def optimal_binning_multicol(dataframe: DataFrame, logger: Logger, columns_to_bin: list[str], target_column: str):
    for column_to_bin in columns_to_bin:
        logger.info(f"Aplicando binning na coluna: {column_to_bin}") if logger else print(f"Binning para {column_to_bin}")
        step_df = dataframe.select(column_to_bin, target_column)
        x = np.array(step_df.select(column_to_bin).rdd.flatMap(lambda x: x).collect())
        y = np.array(step_df.select(target_column).rdd.flatMap(lambda x: x).collect())

        optb = OptimalBinning(
            name=column_to_bin,
            min_n_bins=2,
            max_n_bins=10,
            dtype='numerical',
            monotonic_trend='ascending',
            solver="cp"
        )

        optb.fit(x, y)
        optb.transform(x, metric='woe')

        print(optb.binning_table.build())
        print(optb.binning_table.analysis())

def optimal_binning_multicol_to_file(
    dataframe: DataFrame,
    logger: Logger,
    columns_to_bin: list[str],
    target_column: str,
    output_filepath: str  # Novo parâmetro para o caminho do arquivo de saída
):
    original_stdout = sys.stdout  # Salva o stdout original

    # Abre o arquivo em modo de anexação ('a').
    # Use 'w' para sobrescrever o arquivo a cada chamada.
    with open(output_filepath, 'a', encoding='utf-8') as f_out:
        sys.stdout = f_out  # Redireciona stdout para o arquivo

        try:
            for column_to_bin in columns_to_bin:
                if logger:
                    # Esta mensagem do logger irá para o arquivo se o logger imprimir no stdout.
                    logger.info(f"Aplicando binning na coluna: {column_to_bin}")
                else:
                    # Esta mensagem print irá para o arquivo.
                    print(f"Binning para {column_to_bin}")

                step_df = dataframe.select(column_to_bin, target_column)

                try:
                    # Coleta de dados (cuidado com .collect() em grandes datasets no Spark)
                    x_list = step_df.select(column_to_bin).rdd.flatMap(lambda row_item: row_item).collect()
                    y_list = step_df.select(target_column).rdd.flatMap(lambda row_item: row_item).collect()

                    if not x_list or not y_list:
                        print(f"AVISO: Dados vazios para x ou y na coluna {column_to_bin}. Pulando.")
                        continue
                    if len(x_list) != len(y_list):
                        print(f"ERRO: x e y têm comprimentos diferentes para {column_to_bin}. "
                              f"len(x)={len(x_list)}, len(y)={len(y_list)}. Pulando.")
                        continue


                    x = np.array(x_list)
                    y = np.array(y_list)

                except Exception as e:
                    print(f"ERRO ao coletar ou converter dados para a coluna {column_to_bin}: {e}")
                    if logger: logger.error(f"ERRO ao coletar dados para {column_to_bin}: {e}")
                    continue # Pula para a próxima coluna

                # Verifica se há variabilidade suficiente em y ou se y é constante
                if len(np.unique(y)) < 2:
                    print(f"AVISO: A coluna alvo '{target_column}' tem menos de 2 valores únicos "
                          f"para os dados da coluna '{column_to_bin}'. "
                          f"OptimalBinning pode falhar ou produzir resultados não significativos. Pulando binning para '{column_to_bin}'.")
                    if logger: logger.info(f"Pulando binning para {column_to_bin} devido à variabilidade insuficiente em y.")
                    continue

                optb = OptimalBinning(
                    name=column_to_bin,
                    min_n_bins=2,
                    max_n_bins=10,
                    dtype='numerical', # Certifique-se de que 'numerical' é apropriado ou ajuste conforme necessário
                    monotonic_trend='ascending', # Ou 'descending', 'auto', 'auto_heuristic', None
                    solver="cp" # Ou "mip"
                )

                try:
                    optb.fit(x, y)
                    # A transformação é calculada, mas seu resultado não era impresso no original.
                    # Se desejar ver os valores WoE no arquivo, você precisaria imprimi-los.
                    # Ex: transformed_x_woe = optb.transform(x, metric='woe')
                    # print(f"Valores WoE transformados (amostra): {transformed_x_woe[:5]}")

                    print(f"\n--- Resultados para a coluna: {column_to_bin} ---")
                    # .build() geralmente retorna um DataFrame. print() mostrará sua representação textual.
                    print("Tabela de Binning (Build):")
                    print(optb.binning_table.build())
                    print("\nAnálise da Tabela de Binning:")
                    # .analysis() geralmente imprime a análise e retorna None.
                    # A chamada print() aqui garante que qualquer cabeçalho que você adicionar seja impresso.
                    # A saída de analysis() em si já será direcionada para o arquivo.
                    optb.binning_table.analysis()
                    print(f"--- Fim dos resultados para a coluna: {column_to_bin} ---\n")

                except Exception as e:
                    print(f"ERRO durante o processo de OptimalBinning para a coluna {column_to_bin}: {e}")
                    if logger: logger.error(f"ERRO no OptimalBinning para {column_to_bin}: {e}")

        finally:
            sys.stdout = original_stdout  # Restaura o stdout original SEMPRE
            # O arquivo f_out é fechado automaticamente ao sair do bloco 'with'

def parse_binning_log_for_application(log_content):
    """
    Analisa o conteúdo do log para extrair as definições de bin para cada variável.
    Retorna um dicionário onde as chaves são nomes de colunas e os valores são listas de regras de bin.
    Cada regra é um dicionário com 'label' (nome do bin) e 'condition_lambda' (função para aplicar).
    """
    all_binning_rules = {}
    
    # Regex para capturar cada bloco de variável
    variable_blocks = re.finditer(
        r"Binning para (.*?)\n.*?Tabela de Binning \(Build\):\n(.*?)(?=\nAnálise da Tabela de Binning:|\n--- Fim dos resultados para a coluna:)",
        log_content,
        re.DOTALL
    )

    for block in variable_blocks:
        col_name = block.group(1).strip()
        table_content = block.group(2).strip()
        
        rules = []
        lines = table_content.split('\n')
        
        header_skipped = False
        
        for line in lines:
            if not header_skipped:
                if "Bin" in line and "Count" in line: # Identifica linha de cabeçalho
                    header_skipped = True
                continue
            
            if "Totals" in line or line.strip() == "" or line.strip().startswith("["): # Linha de totais ou informação de formato
                continue

            parts = re.split(r'\s{2,}', line.strip()) # Divide por 2 ou mais espaços
            
            if not parts or len(parts) < 2: 
                # print(f"DEBUG: Linha curta ou malformada ignorada: '{line.strip()}' para a coluna '{col_name}'")
                continue
            
            try:
                # Verifica se parts[0] é realmente um índice numérico
                int(parts[0]) 
                bin_label_from_log = parts[1].strip() 
            except ValueError:
                # print(f"DEBUG: Linha não parece ser um bin de dados válido (primeiro elemento não é número): '{line.strip()}' para a coluna '{col_name}'. Pulando.")
                continue
            except IndexError:
                # print(f"DEBUG: IndexError ao tentar acessar parts[1] para a linha: '{line.strip()}' na coluna '{col_name}'. Pulando.")
                continue
            
            # Lógica para criar a condição lambda
            if bin_label_from_log == "Missing":
                rules.append({
                    'label': "Missing", 
                    'condition_str': f"pd.isna(`{col_name}`)"
                })
            elif bin_label_from_log == "Special":
                rules.append({
                    'label': "Special",
                    'condition_str': f"`{col_name}` == '%%SPECIAL_VALUE_PLACEHOLDER%%'" # Ajuste se necessário
                })
            else: # Bins numéricos
                # Regex ajustadas para capturar notação científica, e.g., 1.23e-4
                # E para serem case-insensitive para 'inf'
                match_inf_val = re.match(r"\((-inf),\s*(-?\d+\.?\d*(?:e-?\d+)?)\)", bin_label_from_log, re.IGNORECASE)
                match_val_inf = re.match(r"\[(-?\d+\.?\d*(?:e-?\d+)?),\s*(inf)\)", bin_label_from_log, re.IGNORECASE)
                match_val_val = re.match(r"\[(-?\d+\.?\d*(?:e-?\d+)?),\s*(-?\d+\.?\d*(?:e-?\d+)?)\)", bin_label_from_log, re.IGNORECASE)
                match_inf_inf = re.match(r"\((-inf),\s*(inf)\)", bin_label_from_log, re.IGNORECASE)

                if match_inf_inf:
                    rules.append({
                        'label': bin_label_from_log,
                        'condition_str': f"~pd.isna(`{col_name}`)" # Assume que se não é Missing ou Special, cai aqui
                    })
                elif match_inf_val:
                    upper_str = match_inf_val.group(2)
                    try:
                        upper = float(upper_str)
                        rules.append({
                            'label': bin_label_from_log,
                            'condition_str': f"(~pd.isna(`{col_name}`)) & (`{col_name}` < {upper})"
                        })
                    except ValueError:
                        print(f"AVISO: Não foi possível converter o limite superior '{upper_str}' para float no bin '{bin_label_from_log}' da coluna '{col_name}'. Pulando.")
                elif match_val_inf:
                    lower_str = match_val_inf.group(1)
                    try:
                        lower = float(lower_str)
                        rules.append({
                            'label': bin_label_from_log,
                            'condition_str': f"(~pd.isna(`{col_name}`)) & (`{col_name}` >= {lower})"
                        })
                    except ValueError:
                         print(f"AVISO: Não foi possível converter o limite inferior '{lower_str}' para float no bin '{bin_label_from_log}' da coluna '{col_name}'. Pulando.")
                elif match_val_val:
                    lower_str = match_val_val.group(1)
                    upper_str = match_val_val.group(2)
                    try:
                        lower = float(lower_str)
                        upper = float(upper_str)
                        rules.append({
                            'label': bin_label_from_log,
                            'condition_str': f"(~pd.isna(`{col_name}`)) & (`{col_name}` >= {lower}) & (`{col_name}` < {upper})"
                        })
                    except ValueError:
                        print(f"AVISO: Não foi possível converter limites '{lower_str}' ou '{upper_str}' para float no bin '{bin_label_from_log}' da coluna '{col_name}'. Pulando.")
                else:
                    print(f"AVISO: Padrão de bin numérico não reconhecido '{bin_label_from_log}' para a coluna '{col_name}'. Pulando este bin.")
        
        if rules:
            all_binning_rules[col_name] = rules
            
    return all_binning_rules

def parse_metrics_from_log(log_content):
    """
    Analisa o conteúdo do log para extrair WoE, IV, JS e Cramer's V para cada variável.
    """
    metrics_data = []
    
    # Regex para capturar cada bloco de variável completo
    variable_blocks_full = re.finditer(
        r"Binning para (.*?)\n(.*?)(?=\nBinning para |\Z)", # Captura até o próximo "Binning para" ou fim do arquivo
        log_content,
        re.DOTALL
    )

    for block in variable_blocks_full:
        col_name = block.group(1).strip()
        content_block = block.group(2)
        
        woe_entries = []
        # Extrair WoE da Tabela de Binning
        tabela_match = re.search(r"Tabela de Binning \(Build\):\n(.*?)(?=\nAnálise da Tabela de Binning:|\n--- Fim dos resultados para a coluna:)", content_block, re.DOTALL)
        if tabela_match:
            table_content = tabela_match.group(1).strip()
            lines = table_content.split('\n')
            header_skipped = False
            woe_col_idx = -1 # Para determinar dinamicamente o índice da coluna WoE

            for line_idx, line in enumerate(lines):
                if not header_skipped:
                    if "Bin" in line and "WoE" in line:
                        header_skipped = True
                        # Tenta encontrar o índice da coluna WoE no cabeçalho
                        header_parts = re.split(r'\s{2,}', line.strip())
                        try:
                            woe_col_idx = header_parts.index("WoE")
                        except ValueError:
                            woe_col_idx = -1 # Não encontrado, usará a lógica de fallback
                        # print(f"DEBUG: Coluna '{col_name}', Cabeçalho: {header_parts}, WoE Idx: {woe_col_idx}")
                    continue
                
                if "Totals" in line or line.strip() == "" or line.strip().startswith("["):
                    continue
                
                parts = re.split(r'\s{2,}', line.strip())
                
                if not parts or len(parts) < 2:
                    continue

                try:
                    # Verifica se parts[0] é realmente um índice numérico
                    int(parts[0]) 
                    bin_label = parts[1].strip() 
                except (ValueError, IndexError):
                    # print(f"DEBUG: Linha não parece ser um bin de dados válido (índice ou label): '{line.strip()}' para a coluna '{col_name}'. Pulando WoE.")
                    continue
                
                try:
                    woe_val_str = ""
                    # Se o índice da coluna WoE foi encontrado no cabeçalho E é válido para esta linha
                    if woe_col_idx != -1 and woe_col_idx < len(parts) and re.match(r"^-?\d+\.\d*(?:e-?\d+)?$", parts[woe_col_idx].strip()):
                        woe_val_str = parts[woe_col_idx].strip()
                    else: # Lógica de fallback se o índice do cabeçalho falhou ou não foi encontrado
                        # O WoE geralmente é a 7ª coluna de dados (índice 6, se a primeira coluna de dados é parts[1])
                        # Isso significa que na lista 'parts', seria parts[1+6] = parts[7]
                        if len(parts) > 7 and re.match(r"^-?\d+\.\d*(?:e-?\d+)?$", parts[7].strip()):
                             woe_val_str = parts[7].strip()
                        # Tentativa para o caso onde a coluna Event Rate é larga e empurra WoE para parts[8]
                        elif len(parts) > 8 and re.match(r"^-?\d+\.\d*(?:e-?\d+)?$", parts[8].strip()):
                             woe_val_str = parts[8].strip()
                        # Tentativa em parts[6] (menos provável se parts[0] é índice e parts[1] é Bin)
                        elif len(parts) > 6 and re.match(r"^-?\d+\.\d*(?:e-?\d+)?$", parts[6].strip()):
                             woe_val_str = parts[6].strip()
                        else: # Tentar varrer as últimas colunas
                            for i in range(len(parts) -1, 3, -1): # Começa do fim, até depois das primeiras colunas
                                if re.match(r"^-?\d+\.\d*(?:e-?\d+)?$", parts[i].strip()):
                                    woe_val_str = parts[i].strip()
                                    break
                    
                    if woe_val_str:
                        woe_val = float(woe_val_str)
                        woe_entries.append(f"{bin_label}: {woe_val:.6f}")
                    else:
                        # Não registrar WoE para Special se Count (parts[2]) é 0
                        if not (bin_label == "Special" and len(parts) > 2 and parts[2].strip() == '0'):
                             woe_entries.append(f"{bin_label}: N/A (parse error WoE)")
                except (ValueError, IndexError) as e:
                    woe_entries.append(f"{bin_label}: N/A (error WoE: {e})")
            
        woe_str = "; ".join(woe_entries) if woe_entries else "N/A"

        # Extrair outras métricas da Análise da Tabela de Binning
        iv_jeffrey_val = "N/A" # Usar _val para não confundir com a string formatada
        js_shannon_val = "N/A"
        cramers_v_val = "N/A"

        analise_match = re.search(r"Análise da Tabela de Binning:\n-*\nOptimalBinning: Binary Binning Table Analysis\n-*\n\s*General metrics\n(.*?)(?=\n\s*Monotonic trend|\n\s*Significance tests|\n--- Fim dos resultados)", content_block, re.DOTALL)
        if analise_match:
            general_metrics_text = analise_match.group(1)
            
            iv_match = re.search(r"IV \(Jeffrey\)\s+([-\d\.]+)", general_metrics_text)
            if iv_match:
                try:
                    iv_jeffrey_val = float(iv_match.group(1))
                except ValueError:
                    pass # Mantém "N/A"
            
            js_match = re.search(r"JS \(Jensen-Shannon\)\s+([-\d\.]+)", general_metrics_text)
            if js_match:
                try:
                    js_shannon_val = float(js_match.group(1))
                except ValueError:
                    pass
                
            cv_match = re.search(r"Cramer's V\s+([-\d\.]+)", general_metrics_text)
            if cv_match:
                try:
                    cramers_v_val = float(cv_match.group(1))
                except ValueError:
                    pass
        
        metrics_data.append({
            "Variável": col_name,
            "WoE (Bin: Valor)": woe_str,
            "IV (Jeffrey)": iv_jeffrey_val,
            "JS (Jensen-Shannon)": js_shannon_val,
            "Cramer's V": cramers_v_val
        })
        
    return pd.DataFrame(metrics_data)

def apply_binning_rules_to_spark_dataframe(spark_df, all_binning_rules):
    """
    Aplica as regras de binning extraídas a um DataFrame PySpark.
    Cria novas colunas para cada variável binnada com o sufixo '_binned'.
    """
    df_binned = spark_df # Em PySpark, DataFrames são imutáveis, então criamos novas colunas em df_binned

    for col_name, rules_for_col in all_binning_rules.items():
        if col_name not in df_binned.columns:
            print(f"AVISO (apply_binning_spark): Coluna '{col_name}' das regras não encontrada no DataFrame. Pulando.")
            continue

        binned_col_name = f"{col_name}_binned"
        
        # Reordenar regras para priorizar 'Missing' e 'Special'
        ordered_rules = []
        numeric_rules = []
        special_rule = None
        missing_rule = None

        for rule in rules_for_col:
            if rule['label'] == "Missing":
                missing_rule = rule
            elif rule['label'] == "Special":
                special_rule = rule
            else:
                numeric_rules.append(rule)
        
        if missing_rule:
            ordered_rules.append(missing_rule)
        if special_rule:
            ordered_rules.append(special_rule)
        ordered_rules.extend(numeric_rules)

        # Construir a expressão 'when' do Spark
        # A primeira condição na lista `ordered_rules` será a mais interna no `otherwise`
        # ou a primeira no `when` se pensarmos da esquerda para a direita.
        
        # Começamos com um valor default. Se a última regra for um catch-all numérico, 
        # este default pode não ser atingido se Missing/Special cobrirem tudo.
        current_when_expr = lit('Unbinned_Fallback_Spark') 

        # Iterar pelas regras na ordem inversa para construir a cadeia de when/otherwise corretamente
        # A última regra na `ordered_rules` se torna a condição mais externa (ou a primeira `when`)
        for rule in reversed(ordered_rules):
            label = rule['label']
            condition_str_pandas = rule['condition_str'] # Ex: "pd.isna(`coluna`)" ou "(`coluna` < 10)"

            # --- TRADUÇÃO DA CONDIÇÃO PANDAS PARA SPARK ---
            # Esta é a parte mais complexa e depende de como suas condition_str são formadas.
            # Exemplo de tradução:
            spark_condition = None
            if label == "Missing":
                spark_condition = (isnan(col(col_name))) | (isnull(col(col_name)))
            elif label == "Special":
                # Supondo que %%SPECIAL_VALUE_PLACEHOLDER%% seja uma string
                # Se for um número, não use aspas simples em torno do placeholder na substituição
                special_val_placeholder = "%%SPECIAL_VALUE_PLACEHOLDER%%" 
                # Você precisaria substituir o placeholder pelo valor real se aplicável
                # Ex: if special_val_placeholder == "MEU_VALOR_ESPECIAL_STR":
                #         spark_condition = (col(col_name) == lit("MEU_VALOR_ESPECIAL_STR"))
                # Ou se for um número:
                #         spark_condition = (col(col_name) == lit(-999))
                # Por enquanto, uma condição que provavelmente não será verdadeira:
                if "%%SPECIAL_VALUE_PLACEHOLDER%%" in condition_str_pandas : # Só tenta se o placeholder estiver lá
                    # Aqui você precisaria definir qual é o valor especial REAL
                    # Se o placeholder NÃO for substituído, esta condição provavelmente nunca será verdadeira.
                    # Exemplo: se o valor especial é -999
                    # spark_condition = (col(col_name) == lit(-999)) 
                    # Por agora, vamos deixar uma condição que não será atendida facilmente
                    # para evitar erros se o placeholder não for substituído.
                    #print(f"DEBUG: Regra especial para {col_name} com placeholder. Defina o valor real.")
                    pass # Ou crie uma condição que não seja atendida (col(col_name) == lit("%%NEVER_MATCH_THIS%%"))
                else: # se o placeholder não estiver na string, algo está errado
                    print(f"AVISO: Regra 'Special' para {col_name} sem placeholder reconhecido: {condition_str_pandas}")


            else: # Bins numéricos
                # Exemplo: condition_str_pandas = "(~pd.isna(`col_name`)) & (`col_name` < 10.0)"
                # Precisamos extrair os operadores e valores
                
                # Simplificando, vamos tentar analisar a estrutura comum:
                # `(~pd.isna(`col_name`))` é implícito se não for Missing/Special
                # `(`col_name` < X)`
                # `(`col_name` >= X)`
                # `((`col_name` >= X) & (`col_name` < Y))`
                # `~pd.isna(`col_name`)` -> para o bin (-inf, inf)

                # Remover a parte de não-nulo, pois já tratamos Missing
                processed_cond_str = condition_str_pandas.replace(f"(~pd.isna(`{col_name}`)) & ", "")
                processed_cond_str = processed_cond_str.replace(f"~pd.isna(`{col_name}`)", "True") # Para o caso (-inf, inf)
                
                # Regex para extrair comparações
                m_lt = re.search(r"`" + re.escape(col_name) + r"`\s*<\s*(-?\d+\.?\d*(?:e-?\d+)?)", processed_cond_str)
                m_gte = re.search(r"`" + re.escape(col_name) + r"`\s*>=\s*(-?\d+\.?\d*(?:e-?\d+)?)", processed_cond_str)
                m_single_true = (processed_cond_str == "True") # Para o caso (-inf, inf)

                if m_gte and m_lt: # Faixa [lower, upper)
                    lower = float(m_gte.group(1))
                    upper = float(m_lt.group(1))
                    spark_condition = (col(col_name) >= lower) & (col(col_name) < upper)
                elif m_lt: # Faixa (-inf, upper)
                    upper = float(m_lt.group(1))
                    spark_condition = (col(col_name) < upper)
                elif m_gte: # Faixa [lower, inf)
                    lower = float(m_gte.group(1))
                    spark_condition = (col(col_name) >= lower)
                elif m_single_true: # Caso (-inf, inf)
                    # Esta será a última condição numérica na ordem inversa, então ela se aplica se não for NaN/Special
                    # e se nenhuma outra condição numérica mais específica foi atendida.
                    # Para Spark, podemos simplesmente não adicionar uma condição específica aqui
                    # e deixar que caia no 'otherwise' que será esta label se nenhuma anterior bater.
                    # No entanto, para a construção when().otherwise(), é mais fácil ter uma condição.
                    # Se for o último (ou seja, a regra mais genérica numérica),
                    # o otherwise do when anterior já o cobriria.
                    # Mas, como estamos construindo de dentro para fora, é melhor ter uma condição explícita.
                    # A condição ~isnan já foi tratada implicitamente, pois Missing é avaliado primeiro.
                    spark_condition = (~isnan(col(col_name))) & (~isnull(col(col_name))) # Garante que não é nulo

                else:
                    print(f"AVISO (apply_binning_spark): Não foi possível traduzir a condição numérica '{condition_str_pandas}' para Spark para a coluna '{col_name}'.")

            if spark_condition is not None:
                current_when_expr = when(spark_condition, lit(label)).otherwise(current_when_expr)
            # Se spark_condition for None (ex: Special não configurado), ele mantém o current_when_expr anterior.
            
        df_binned = df_binned.withColumn(binned_col_name, current_when_expr)
            
    return df_binned

def remove_colunas_com_baixo_percentual_unicidade(
    dataframe: DataFrame, logger: Logger, colunas_selecionadas: list[str] | None = None
) -> tuple[dict[str, float], DataFrame]:
    dicionario_metricas: dict = {}
    colunas_elegiveis_analise = dataframe.columns
    lista_colunas_inelegiveis: list[str] = []

    if colunas_selecionadas:
        del colunas_elegiveis_analise
        colunas_elegiveis_analise = validate_params(
            dataframe, logger, colunas_selecionadas
        )

    for col in colunas_elegiveis_analise:
        count_total_coluna = dataframe.select(col).count()
        count_distinct_coluna = dataframe.select(col).distinct().count()
        pct_uniqueness = count_distinct_coluna / count_total_coluna
        if pct_uniqueness < 0.01:
            lista_colunas_inelegiveis.append(col)
        dicionario_metricas[col] = pct_uniqueness

    colunas_elegiveis = list(
        set(colunas_elegiveis_analise).intersection(
            set(colunas_elegiveis_analise).difference(set(lista_colunas_inelegiveis))
        )
    )
    dataframe = dataframe.select(*colunas_elegiveis)

    return dicionario_metricas, dataframe


# ------------------------------------
#
#                IMPORTANDO TABELA
#
# -----------------------------------------

# caminho_df_final = f"{BASE_FINAL}/base_join_7"
# padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
# arquivos = glob.glob(padrao_arquivos)

# df_final = spark.read.option("mergeSchema", "true").parquet(*arquivos)

# novos_nomes_colunas = [c.replace('.', '_') for c in df_final.columns]

# df_final = df_final.toDF(*novos_nomes_colunas)

# print("\n ------------------ \n Informações da tabela Final \n ------------------ \n ")

# resultado = split_columns_in_types(df_final, colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra"])

# categoricas = resultado["categoricas"]
# numericas = resultado["numericas"]
# datas = resultado["datas"]
# outros = resultado["outros"]

# print(f"Número de linhas: {df_final.count()}")
# print(f"Número de colunas: {len(df_final.columns)}\n")

# print(f"-- Número de colunas categoricas: {len(categoricas)}")
# print(f"-- Número de colunas numericas: {len(numericas)}")
# print(f"-- Número de colunas datas: {len(datas)}")
# print(f"-- Número de colunas outros: {len(outros)}\n")

# -----------------------------------------
#
#                REMOVENDO VARIÁVEIS
#
# -----------------------------------------

# logger = logging.getLogger("NullLogger")
# logger.setLevel(logging.INFO)
# logger.addHandler(logging.StreamHandler())

# metricas, df_filtrado = remove_high_null_columns(
#     dataframe=df_final,
#     logger=logger,
#     colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra"]
# )

# colunas_removidas = [col for col, ratio in metricas.items() if ratio >= 0.90]
# qtd_removidas = len(colunas_removidas)

# print(f"Colunas removidas (>= 90% nulos): {colunas_removidas}")
# print(f"Quantidade de colunas removidas: {qtd_removidas}")

# caminho_saida = str(BASE_TRATADA)

# df_filtrado.write.parquet(caminho_saida, mode="overwrite")

# -----------------------------------------
#
#                TRATAMENTO 1 
#
# -----------------------------------------

caminho_df_final = str(BASE_TRATADA)
padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

df_trat1 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

#print("\n ------------------ \n Informações da tabela tratada - 1 \n ------------------ \n ")

resultado = split_columns_in_types(df_trat1, colunas_chave=["case_id", "Data_referencia", "date_decision", "target", "tipo_amostra",  'WEEK_NUM', "MONTH"])

categoricas = resultado["categoricas"]
var_cat = ['Categoria_mais_frequente_isbidproduct_390L_3_0M','Categoria_mais_frequente_isbidproduct_390L_6_0M'] 
categoricas.extend(var_cat)

numericas = resultado["numericas"]

var_num = ['diff_responsedate_4527233D3M',
 'Max_num_letras_cancelreason_3545846M_3_0M',
 'Min_num_letras_credtype_587L_3_0M',
 'Min_num_letras_profession_152M_3_0M',
 'Total_registros_education_1138M_3_0M',
 'Num_categorias_distintas_rejectreason_755M_6_0M',
 'Min_num_letras_cancelreason_3545846M_3_0M',
 'Total_registros_rejectreason_755M_3_0M',
 'Num_categorias_distintas_education_1138M_6_0M',
 '0_Contagem_downpmt_134A_6_0M',
 'recorddate_4527225D_grupo_minimo1M',
 'Num_categorias_distintas_postype_4733339M_3_0M',
 'Min_num_letras_cancelreason_3545846M_6_0M',
 '0_Contagem_credamount_590A_3_0M',
 'Total_registros_status_219L_3_0M',
 'name_4527232M_frequencia_modo1M',
 'Max_num_letras_postype_4733339M_3_0M',
 'name_4527232M_frequencia_modo6M',
 'name_4527232M_contagem_total1M',
 'name_4527232M_contagem_distintos3M',
 'recorddate_4527225D_grupo_soma6M',
 'Min_num_letras_inittransactioncode_279L_3_0M',
 '0_Contagem_actualdpd_943P_3_0M',
 'Max_num_letras_profession_152M_6_0M',
 'Num_categorias_distintas_isbidproduct_390L_6_0M',
 'Num_categorias_distintas_status_219L_6_0M',
 'Max_num_letras_status_219L_3_0M',
 'Total_registros_cancelreason_3545846M_6_0M',
 'Max_num_letras_district_544M_3_0M',
 '0_Contagem_credacc_credlmt_575A_6_0M',
 'Total_registros_inittransactioncode_279L_3_0M',
 'Min_num_letras_profession_152M_6_0M',
 'Min_num_letras_status_219L_6_0M',
 'Min_num_letras_inittransactioncode_279L_6_0M',
 'Total_registros_status_219L_6_0M',
 'Min_num_letras_status_219L_3_0M',
 'Min_num_letras_district_544M_3_0M',
 'diff_responsedate_4527233D1M',
 'Min_num_letras_postype_4733339M_6_0M',
 'Total_registros_profession_152M_3_0M',
 'Total_registros_credtype_587L_6_0M',
 'recorddate_4527225D_grupo_soma3M',
 'Max_num_letras_isbidproduct_390L_3_0M',
 'recorddate_4527225D_grupo_minimo3M',
 '0_Contagem_mainoccupationinc_437A_6_0M',
 'Max_num_letras_education_1138M_6_0M',
 'Max_num_letras_education_1138M_3_0M',
 'recorddate_4527225D_grupo_soma1M',
 'recorddate_4527225D_grupo_range3M',
 'Min_num_letras_rejectreason_755M_3_0M',
 'Total_registros_district_544M_6_0M',
 'Min_num_letras_education_1138M_6_0M',
 'Total_registros_profession_152M_6_0M',
 'Num_categorias_distintas_cancelreason_3545846M_6_0M',
 'Total_registros_rejectreason_755M_6_0M',
 'Min_num_letras_credtype_587L_6_0M',
 'diff_responsedate_4527233D6M',
 'Max_num_letras_rejectreason_755M_6_0M',
 'Num_categorias_distintas_inittransactioncode_279L_6_0M',
 'Num_categorias_distintas_status_219L_3_0M',
 'Num_categorias_distintas_credtype_587L_3_0M',
 'Total_registros_credtype_587L_3_0M',
 'Max_num_letras_cancelreason_3545846M_6_0M',
 'Total_registros_isbidproduct_390L_3_0M',
 'Total_registros_inittransactioncode_279L_6_0M',
 'Num_categorias_distintas_cancelreason_3545846M_3_0M',
 '0_Contagem_mainoccupationinc_437A_3_0M',
 'recorddate_4527225D_grupo_range6M',
 'Min_num_letras_rejectreason_755M_6_0M',
 'name_4527232M_contagem_total3M',
 'Num_categorias_distintas_credtype_587L_6_0M',
 'Total_registros_postype_4733339M_3_0M',
 'Max_num_letras_credtype_587L_3_0M',
 'name_4527232M_contagem_distintos1M',
 'Min_num_letras_district_544M_6_0M',
 'diff_lastapplicationdate_877D6M',
 'Num_categorias_distintas_district_544M_6_0M',
 'Total_registros_district_544M_3_0M',
 '0_Contagem_credacc_credlmt_575A_3_0M',
 'recorddate_4527225D_grupo_maximo6M',
 'Min_num_letras_isbidproduct_390L_3_0M',
 'Num_categorias_distintas_isbidproduct_390L_3_0M',
 'Max_num_letras_isbidproduct_390L_6_0M',
 'name_4527232M_frequencia_modo3M',
 'Num_categorias_distintas_profession_152M_6_0M',
 'Max_num_letras_credtype_587L_6_0M',
 '0_Contagem_annuity_853A_6_0M',
 'Total_registros_education_1138M_6_0M',
 '0_Contagem_actualdpd_943P_6_0M',
 'Min_num_letras_postype_4733339M_3_0M',
 'Num_categorias_distintas_education_1138M_3_0M',
 '0_Contagem_credamount_590A_6_0M',
 'recorddate_4527225D_grupo_range1M',
 'diff_lastapplicationdate_877D3M',
 'Max_num_letras_district_544M_6_0M',
 'name_4527232M_contagem_distintos6M',
 'Num_categorias_distintas_district_544M_3_0M',
 'Max_num_letras_rejectreason_755M_3_0M',
 'Max_num_letras_status_219L_6_0M',
 'Num_categorias_distintas_inittransactioncode_279L_3_0M',
 'recorddate_4527225D_grupo_maximo1M',
 'Max_num_letras_postype_4733339M_6_0M',
 'Num_categorias_distintas_postype_4733339M_6_0M',
 'name_4527232M_contagem_total6M',
 '0_Contagem_downpmt_134A_3_0M',
 'recorddate_4527225D_grupo_minimo6M',
 'Num_categorias_distintas_rejectreason_755M_3_0M',
 'Total_registros_isbidproduct_390L_6_0M',
 'Max_num_letras_inittransactioncode_279L_3_0M',
 'recorddate_4527225D_grupo_maximo3M',
 'Max_num_letras_inittransactioncode_279L_6_0M',
 'Max_num_letras_profession_152M_3_0M',
 '0_Contagem_annuity_853A_3_0M',
 'Min_num_letras_education_1138M_3_0M',
 'Num_categorias_distintas_profession_152M_3_0M',
 'Total_registros_postype_4733339M_6_0M',
 'Total_registros_cancelreason_3545846M_3_0M',
 'Min_num_letras_isbidproduct_390L_6_0M']
numericas.extend(var_num)

datas = resultado["datas"]
outros = resultado["outros"]

remover = ['diff_responsedate_4527233D3M',
 'Max_num_letras_cancelreason_3545846M_3_0M',
 'Min_num_letras_credtype_587L_3_0M',
 'Min_num_letras_profession_152M_3_0M',
 'Total_registros_education_1138M_3_0M',
 'Num_categorias_distintas_rejectreason_755M_6_0M',
 'Min_num_letras_cancelreason_3545846M_3_0M',
 'Total_registros_rejectreason_755M_3_0M',
 'Num_categorias_distintas_education_1138M_6_0M',
 '0_Contagem_downpmt_134A_6_0M',
 'recorddate_4527225D_grupo_minimo1M',
 'Num_categorias_distintas_postype_4733339M_3_0M',
 'Min_num_letras_cancelreason_3545846M_6_0M',
 '0_Contagem_credamount_590A_3_0M',
 'Total_registros_status_219L_3_0M',
 'name_4527232M_frequencia_modo1M',
 'Max_num_letras_postype_4733339M_3_0M',
 'name_4527232M_frequencia_modo6M',
 'name_4527232M_contagem_total1M',
 'name_4527232M_contagem_distintos3M',
 'recorddate_4527225D_grupo_soma6M',
 'Min_num_letras_inittransactioncode_279L_3_0M',
 '0_Contagem_actualdpd_943P_3_0M',
 'Max_num_letras_profession_152M_6_0M',
 'Num_categorias_distintas_isbidproduct_390L_6_0M',
 'Num_categorias_distintas_status_219L_6_0M',
 'Max_num_letras_status_219L_3_0M',
 'Total_registros_cancelreason_3545846M_6_0M',
 'Max_num_letras_district_544M_3_0M',
 '0_Contagem_credacc_credlmt_575A_6_0M',
 'Total_registros_inittransactioncode_279L_3_0M',
 'Min_num_letras_profession_152M_6_0M',
 'Min_num_letras_status_219L_6_0M',
 'Min_num_letras_inittransactioncode_279L_6_0M',
 'Total_registros_status_219L_6_0M',
 'Min_num_letras_status_219L_3_0M',
 'Min_num_letras_district_544M_3_0M',
 'diff_responsedate_4527233D1M',
 'Min_num_letras_postype_4733339M_6_0M',
 'Total_registros_profession_152M_3_0M',
 'Total_registros_credtype_587L_6_0M',
 'recorddate_4527225D_grupo_soma3M',
 'Max_num_letras_isbidproduct_390L_3_0M',
 'recorddate_4527225D_grupo_minimo3M',
 '0_Contagem_mainoccupationinc_437A_6_0M',
 'Max_num_letras_education_1138M_6_0M',
 'Max_num_letras_education_1138M_3_0M',
 'recorddate_4527225D_grupo_soma1M',
 'recorddate_4527225D_grupo_range3M',
 'Min_num_letras_rejectreason_755M_3_0M',
 'Total_registros_district_544M_6_0M',
 'Min_num_letras_education_1138M_6_0M',
 'Total_registros_profession_152M_6_0M',
 'Num_categorias_distintas_cancelreason_3545846M_6_0M',
 'Total_registros_rejectreason_755M_6_0M',
 'Min_num_letras_credtype_587L_6_0M',
 'diff_responsedate_4527233D6M',
 'Max_num_letras_rejectreason_755M_6_0M',
 'Num_categorias_distintas_inittransactioncode_279L_6_0M',
 'Num_categorias_distintas_status_219L_3_0M',
 'Num_categorias_distintas_credtype_587L_3_0M',
 'Total_registros_credtype_587L_3_0M',
 'Max_num_letras_cancelreason_3545846M_6_0M',
 'Total_registros_isbidproduct_390L_3_0M',
 'Total_registros_inittransactioncode_279L_6_0M',
 'Num_categorias_distintas_cancelreason_3545846M_3_0M',
 '0_Contagem_mainoccupationinc_437A_3_0M',
 'recorddate_4527225D_grupo_range6M',
 'Min_num_letras_rejectreason_755M_6_0M',
 'name_4527232M_contagem_total3M',
 'Num_categorias_distintas_credtype_587L_6_0M',
 'Total_registros_postype_4733339M_3_0M',
 'Max_num_letras_credtype_587L_3_0M',
 'name_4527232M_contagem_distintos1M',
 'Min_num_letras_district_544M_6_0M',
 'diff_lastapplicationdate_877D6M',
 'Num_categorias_distintas_district_544M_6_0M',
 'Total_registros_district_544M_3_0M',
 '0_Contagem_credacc_credlmt_575A_3_0M',
 'recorddate_4527225D_grupo_maximo6M',
 'Min_num_letras_isbidproduct_390L_3_0M',
 'Num_categorias_distintas_isbidproduct_390L_3_0M',
 'Max_num_letras_isbidproduct_390L_6_0M',
 'name_4527232M_frequencia_modo3M',
 'Num_categorias_distintas_profession_152M_6_0M',
 'Max_num_letras_credtype_587L_6_0M',
 '0_Contagem_annuity_853A_6_0M',
 'Total_registros_education_1138M_6_0M',
 '0_Contagem_actualdpd_943P_6_0M',
 'Min_num_letras_postype_4733339M_3_0M',
 'Num_categorias_distintas_education_1138M_3_0M',
 '0_Contagem_credamount_590A_6_0M',
 'recorddate_4527225D_grupo_range1M',
 'diff_lastapplicationdate_877D3M',
 'Max_num_letras_district_544M_6_0M',
 'name_4527232M_contagem_distintos6M',
 'Num_categorias_distintas_district_544M_3_0M',
 'Max_num_letras_rejectreason_755M_3_0M',
 'Max_num_letras_status_219L_6_0M',
 'Num_categorias_distintas_inittransactioncode_279L_3_0M',
 'recorddate_4527225D_grupo_maximo1M',
 'Max_num_letras_postype_4733339M_6_0M',
 'Num_categorias_distintas_postype_4733339M_6_0M',
 'name_4527232M_contagem_total6M',
 '0_Contagem_downpmt_134A_3_0M',
 'recorddate_4527225D_grupo_minimo6M',
 'Num_categorias_distintas_rejectreason_755M_3_0M',
 'Total_registros_isbidproduct_390L_6_0M',
 'Max_num_letras_inittransactioncode_279L_3_0M',
 'recorddate_4527225D_grupo_maximo3M',
 'Max_num_letras_inittransactioncode_279L_6_0M',
 'Max_num_letras_profession_152M_3_0M',
 '0_Contagem_annuity_853A_3_0M',
 'Min_num_letras_education_1138M_3_0M',
 'Num_categorias_distintas_profession_152M_3_0M',
 'Total_registros_postype_4733339M_6_0M',
 'Total_registros_cancelreason_3545846M_3_0M',
 'Min_num_letras_isbidproduct_390L_6_0M',
 'Categoria_mais_frequente_isbidproduct_390L_3_0M','Categoria_mais_frequente_isbidproduct_390L_6_0M']

outros = [item for item in outros if item not in remover]

print(f"Número de linhas: {df_trat1.count()}")
print(f"Número de colunas: {len(df_trat1.columns)}\n")

print(f"-- Número de colunas categoricas: {len(categoricas)}")
print(f"-- Número de colunas numericas: {len(numericas)}")
print(f"-- Número de colunas datas: {len(datas)}")
print(f"-- Número de colunas outros: {len(outros)}\n")

# -----------------------------------------
#
#            CATEGORIZANDO VARIÁVEIS
#
# -----------------------------------------

caminho_df_final = str(BASE_CATEGORIZADA)
padrao_arquivos = os.path.join(caminho_df_final, "*.parquet")
arquivos = glob.glob(padrao_arquivos)

df_trat2 = spark.read.option("mergeSchema", "true").parquet(*arquivos)

output_filepath = f"{REPORTS_DIR}/07_selecao_covariaveis/categoricas/binning_result.txt"

optimal_binning_multicol_to_file(
    dataframe=df_trat2,
    logger=None,
    columns_to_bin=numericas,
    target_column="target",
    output_filepath=output_filepath
)

#--- Carregar o arquivo de log e executar ---

log_file_path = f"{REPORTS_DIR}/07_selecao_covariaveis/categoricas/binning_result.txt" 
try:
    with open(log_file_path, 'r', encoding='utf-8') as f:
        log_content = f.read()
except FileNotFoundError:
    print(f"Erro: Arquivo de log '{log_file_path}' não encontrado.")
    exit()

print("Extraindo regras de binning...")

binning_rules_for_application = parse_binning_log_for_application(log_content)

print("\nAplicando regras de binning ao DataFrame...")
df_final_binnado = apply_binning_rules_to_spark_dataframe(df_trat1, binning_rules_for_application)

df_final_binnado.select(df_final_binnado.columns[-15:]).show(10, truncate=False)

print("\n ------------------ \n Exportando arquivo categorizado \n ------------------ \n ")

caminho_saida = str(BASE_CATEGORIZADA)

df_final_binnado.write.parquet(caminho_saida, mode="overwrite")





