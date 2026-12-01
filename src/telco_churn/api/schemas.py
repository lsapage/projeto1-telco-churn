"""Formato dos dados que a API recebe e devolve (contrato da API).

Os nomes dos campos no JSON são os mesmos das colunas do dataset, para o cliente
chegar à previsão exatamente como chegou ao treino.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SimNao = Literal["Yes", "No"]
# Serviços adicionais: quem não tem o serviço base pode vir como "No ... service"
ServicoTelefone = Literal["Yes", "No", "No phone service"]
ServicoInternet = Literal["Yes", "No", "No internet service"]

# Cliente usado como exemplo no Swagger (primeiro cliente do dataset)
EXEMPLO_CLIENTE = {
    "Tenure Months": 2,
    "Monthly Charges": 53.85,
    "Total Charges": 108.15,
    "Senior Citizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "DSL",
    "Online Security": "Yes",
    "Online Backup": "Yes",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "No",
    "Streaming Movies": "No",
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Mailed check",
}


class Customer(BaseModel):
    """Dados de um cliente; valores fora do domínio são recusados com erro 422."""

    model_config = ConfigDict(json_schema_extra={"examples": [EXEMPLO_CLIENTE]})

    # Contrato e cobrança (valores numéricos)
    tenure_months: int = Field(alias="Tenure Months", ge=0)
    monthly_charges: float = Field(alias="Monthly Charges", ge=0)
    total_charges: float = Field(alias="Total Charges", ge=0)

    # Perfil do cliente
    senior_citizen: SimNao = Field(alias="Senior Citizen")
    partner: SimNao = Field(alias="Partner")
    dependents: SimNao = Field(alias="Dependents")

    # Serviços contratados
    phone_service: SimNao = Field(alias="Phone Service")
    multiple_lines: ServicoTelefone = Field(alias="Multiple Lines")
    internet_service: Literal["DSL", "Fiber optic", "No"] = Field(
        alias="Internet Service"
    )
    online_security: ServicoInternet = Field(alias="Online Security")
    online_backup: ServicoInternet = Field(alias="Online Backup")
    device_protection: ServicoInternet = Field(alias="Device Protection")
    tech_support: ServicoInternet = Field(alias="Tech Support")
    streaming_tv: ServicoInternet = Field(alias="Streaming TV")
    streaming_movies: ServicoInternet = Field(alias="Streaming Movies")

    # Contrato e cobrança (categorias)
    contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        alias="Contract"
    )
    paperless_billing: SimNao = Field(alias="Paperless Billing")
    payment_method: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ] = Field(alias="Payment Method")


class Prediction(BaseModel):
    """Resultado da previsão para um cliente."""

    probabilidade_churn: float = Field(ge=0, le=1)
    lista_retencao: bool  # True = entre os clientes de maior risco (capacidade TOP_K)


class Health(BaseModel):
    """Estado do serviço."""

    status: Literal["ok"]
    modelo_carregado: bool
