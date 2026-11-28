"""Testes da previsão (predict.py)."""

import warnings

import joblib
import pytest

from telco_churn.data import split_features_target
from telco_churn.predict import load_model, predict_churn


@pytest.fixture(scope="module")
def artefato():
    """O modelo versionado em models/, o mesmo que a API vai carregar."""
    return load_model()


@pytest.fixture(scope="module")
def X_real(df_real):
    X, _ = split_features_target(df_real)
    return X


def test_modelo_versionado_carrega_sem_aviso():
    # Aviso vira erro: o modelo salvo deve bater com o scikit-learn instalado
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        artefato = load_model()

    assert set(artefato) == {"pipeline", "limiar", "sklearn_version"}


def test_avisa_quando_versao_do_sklearn_difere(tmp_path):
    caminho = tmp_path / "antigo.joblib"
    joblib.dump({"pipeline": None, "limiar": 0.5, "sklearn_version": "0.0"}, caminho)

    with pytest.warns(UserWarning, match="scikit-learn 0.0"):
        load_model(caminho)


def test_cliente_sozinho_igual_ao_lote(artefato, X_real):
    # Prever um cliente por vez (como na API) dá o mesmo que prever em lote
    lote = X_real.head(5)
    esperado = artefato["pipeline"].predict_proba(lote)[:, 1]

    obtido = [
        predict_churn(cliente, artefato)["probabilidade_churn"]
        for cliente in lote.to_dict("records")
    ]

    assert obtido == pytest.approx(esperado)


def test_aplica_regras_do_clean_ao_dado_bruto(artefato, X_real):
    # Cliente novo, como chega de fora: total em branco e "sem serviço de internet"
    limpo = X_real.iloc[0].to_dict() | {
        "Tenure Months": 0,
        "Total Charges": 0.0,
        "Online Security": "No",
    }
    bruto = limpo | {"Total Charges": " ", "Online Security": "No internet service"}

    assert predict_churn(bruto, artefato) == predict_churn(limpo, artefato)


def test_lista_retencao_inclui_quem_esta_no_limiar(artefato, X_real):
    cliente = X_real.iloc[0].to_dict()
    probabilidade = predict_churn(cliente, artefato)["probabilidade_churn"]

    # Limiar exatamente na probabilidade do cliente: ele entra na lista
    no_limiar = artefato | {"limiar": probabilidade}
    acima = artefato | {"limiar": probabilidade + 0.01}

    assert predict_churn(cliente, no_limiar)["lista_retencao"] is True
    assert predict_churn(cliente, acima)["lista_retencao"] is False
