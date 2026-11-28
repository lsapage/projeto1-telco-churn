"""Previsão de churn de um cliente com o modelo salvo pelo train.py.

É a ponte entre o modelo e a API: recebe os dados de um cliente e devolve a
probabilidade de cancelamento e se ele entra na lista de retenção.
"""

import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from telco_churn.config import MODEL_PATH
from telco_churn.data import clean


def load_model(path: Path = MODEL_PATH) -> dict:
    """Lê o artefato salvo (pipeline + limiar) e avisa se o scikit-learn mudou."""
    artefato = joblib.load(path)

    # Modelo lido numa versão diferente da que o salvou pode prever diferente
    if artefato["sklearn_version"] != sklearn.__version__:
        warnings.warn(
            f"modelo salvo com scikit-learn {artefato['sklearn_version']}, "
            f"instalado {sklearn.__version__}: rode 'uv run task train'",
            stacklevel=2,
        )
    return artefato


def predict_churn(cliente: dict, artefato: dict) -> dict:
    """Probabilidade de cancelamento e se o cliente entra na lista de retenção."""
    # Mesmas regras de negócio aplicadas no treino, antes do pipeline
    df = clean(pd.DataFrame([cliente]))
    probabilidade = float(artefato["pipeline"].predict_proba(df)[0, 1])

    # Acima do limiar, o cliente está entre os de maior risco (capacidade TOP_K)
    return {
        "probabilidade_churn": probabilidade,
        "lista_retencao": probabilidade >= artefato["limiar"],
    }
