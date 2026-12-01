"""Testes da API (api/main.py)."""

import pytest
from fastapi.testclient import TestClient

from telco_churn.api import main
from telco_churn.api.main import app
from telco_churn.api.schemas import EXEMPLO_CLIENTE
from telco_churn.predict import load_model, predict_churn


@pytest.fixture
def client():
    # O "with" executa a subida do serviço (lifespan), que carrega o modelo
    with TestClient(app) as client:
        yield client


@pytest.fixture
def client_sem_modelo(monkeypatch):
    def falha_ao_carregar():
        raise FileNotFoundError("models/churn_model.joblib")

    monkeypatch.setattr(main, "load_model", falha_ao_carregar)
    with TestClient(app) as client:
        yield client


def test_health_informa_modelo_carregado(client):
    resposta = client.get("/health")

    assert resposta.status_code == 200
    assert resposta.json() == {"status": "ok", "modelo_carregado": True}
    assert "X-Process-Time-Ms" in resposta.headers  # middleware de log


def test_predict_igual_a_previsao_direta(client):
    # A API só traduz o JSON: o resultado é o mesmo do predict_churn()
    resposta = client.post("/predict", json=EXEMPLO_CLIENTE)

    assert resposta.status_code == 200
    assert resposta.json() == pytest.approx(
        predict_churn(EXEMPLO_CLIENTE, load_model())
    )


def test_predict_aceita_servico_inexistente_como_no_dataset(client):
    # Cliente sem internet chega como no dataset: "No internet service"
    sem_internet = EXEMPLO_CLIENTE | {"Internet Service": "No"}
    for servico in ["Online Security", "Online Backup", "Device Protection"]:
        sem_internet[servico] = "No internet service"

    assert client.post("/predict", json=sem_internet).status_code == 200


@pytest.mark.parametrize(
    "alteracao",
    [
        {"Contract": "Weekly"},  # categoria que não existe
        {"Tenure Months": -1},  # meses negativos
        {"Monthly Charges": "caro"},  # texto onde se espera número
    ],
)
def test_predict_recusa_valor_invalido(client, alteracao):
    resposta = client.post("/predict", json=EXEMPLO_CLIENTE | alteracao)

    assert resposta.status_code == 422


def test_predict_recusa_campo_ausente(client):
    incompleto = {k: v for k, v in EXEMPLO_CLIENTE.items() if k != "Contract"}

    assert client.post("/predict", json=incompleto).status_code == 422


def test_sem_modelo_servico_fica_no_ar_e_predict_responde_503(client_sem_modelo):
    saude = client_sem_modelo.get("/health")
    previsao = client_sem_modelo.post("/predict", json=EXEMPLO_CLIENTE)

    assert saude.json() == {"status": "ok", "modelo_carregado": False}
    assert previsao.status_code == 503
