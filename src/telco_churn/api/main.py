"""API de previsão de churn: /health e /predict.

Rodar: uv run task api  →  documentação interativa em http://127.0.0.1:8000/docs
"""

import logging
import time
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import Depends, FastAPI, HTTPException, Request

from telco_churn.api.schemas import Customer, Health, Prediction
from telco_churn.predict import load_model, predict_churn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.captureWarnings(True)  # aviso de versão do scikit-learn também vai para o log
logger = logging.getLogger("telco_churn.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega o modelo uma única vez, na subida do serviço."""
    try:
        app.state.artefato = load_model()
    except Exception:
        # Sem modelo o serviço continua no ar: o /health informa e o /predict responde 503
        logger.exception("modelo não carregado")
        app.state.artefato = None
    yield


app = FastAPI(
    title="Previsão de churn — Telco",
    description="Probabilidade de cancelamento de um cliente e se ele entra na lista de retenção.",
    version=version("telco-churn"),
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Registra cada requisição com o tempo de resposta."""
    inicio = time.perf_counter()
    resposta = await call_next(request)
    duracao_ms = (time.perf_counter() - inicio) * 1000

    resposta.headers["X-Process-Time-Ms"] = f"{duracao_ms:.1f}"
    logger.info(
        "%s %s %s %.1f ms",
        request.method,
        request.url.path,
        resposta.status_code,
        duracao_ms,
    )
    return resposta


def get_artefato(request: Request) -> dict:
    """Entrega o modelo já carregado aos endpoints que precisam dele."""
    if request.app.state.artefato is None:
        raise HTTPException(status_code=503, detail="modelo indisponível")
    return request.app.state.artefato


@app.get("/health")
def health(request: Request) -> Health:
    """Serviço no ar e se o modelo foi carregado."""
    return Health(status="ok", modelo_carregado=request.app.state.artefato is not None)


@app.post("/predict")
def predict(cliente: Customer, artefato: dict = Depends(get_artefato)) -> Prediction:
    """Probabilidade de churn do cliente e se ele entra na lista de retenção."""
    # Nomes das colunas do dataset (aliases), como o pipeline foi treinado
    return Prediction(**predict_churn(cliente.model_dump(by_alias=True), artefato))
