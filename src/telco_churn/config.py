"""Configurações centrais do projeto: caminhos, semente e papel de cada coluna."""

from pathlib import Path

# config.py está em src/telco_churn/ → parents[2] é a raiz do repositório
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Caminhos
DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "Telco_customer_churn.xlsx"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"  # pipeline campeão + limiar

# Reprodutibilidade
SEED = 42

# Capacidade de abordagem: fração dos clientes de maior risco na lista de retenção
TOP_K = 0.2

# Alvo
TARGET = "Churn Value"  # 1 = cliente cancelou

# Colunas fora das features, agrupadas pelo motivo da exclusão
DROP_COLS = [
    # Vazamento: só existem depois do cancelamento
    "Churn Label",
    "Churn Reason",
    "Churn Score",
    # Sem informação: identificador ou valor constante
    "CustomerID",
    "Count",
    "Country",
    "State",
    # Geografia: fora do escopo do modelo
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
    # Fora do escopo
    "CLTV",
    # Sensível: fora das features, mas usada na auditoria de fairness
    "Gender",
]

# Features que entram no modelo, separadas pelo tratamento que recebem
NUMERIC_COLS = ["Tenure Months", "Monthly Charges", "Total Charges"]
CATEGORICAL_COLS = [
    # Perfil do cliente
    "Senior Citizen",
    "Partner",
    "Dependents",
    # Serviços contratados
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    # Contrato e cobrança
    "Contract",
    "Paperless Billing",
    "Payment Method",
]
