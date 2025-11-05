# Análise de Privacidade Diferencial em Dados OBD II

## Como Executar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Executar análise

```bash
python differential_privacy_analysis_2cols.py
```

O script irá gerar o arquivo `differential_privacy_report_2cols.txt` com o relatório completo da análise.

## Arquivos do Projeto

### Scripts Python

- **`differential_privacy_analysis_2cols.py`**: Script principal que realiza a análise de privacidade diferencial
  - Carrega dados do dataset OBD II
  - Realiza análise exploratória dos dados originais
  - Aplica privacidade diferencial com diferentes valores de epsilon (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
  - Gera relatório detalhado em texto

### Dados

- **`archive/exp1_14drivers_14cars_dailyRoutes.csv`**: Dataset com dados OBD II
  - 60.439 registros
  - 33 colunas
  - Dados de 14 veículos diferentes

### Relatórios Gerados

- **`differential_privacy_report_2cols.txt`**: Relatório detalhado da análise
  - Análise exploratória dos dados originais (SPEED e BAROMETRIC_PRESSURE)
  - Resultados por nível de privacidade (epsilon)
  - Análise comparativa antes e depois da privacidade diferencial
  - Métricas de qualidade em porcentagem

### Configuração

- **`requirements.txt`**: Dependências Python necessárias
  - pandas
  - numpy
  - scipy

## Colunas Analisadas

- **SPEED**: Velocidade do veículo (altamente sensível)
- **BAROMETRIC_PRESSURE(KPA)**: Pressão barométrica (menos sensível)
