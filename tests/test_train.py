"""Testes do script de treino (train.py)."""

import joblib
import pytest
import sklearn
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from telco_churn import train
from telco_churn.config import TOP_K
from telco_churn.data import split_features_target


@pytest.fixture(scope="module")
def artefato(tmp_path_factory):
    """Roda o treino completo uma vez, salvando numa pasta temporária."""
    caminho = tmp_path_factory.mktemp("models") / "modelo.joblib"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train, "MODEL_PATH", caminho)
        train.main()
    return joblib.load(caminho)


def test_modelo_comeca_sem_ajuste():
    # O treino parte do zero: nada aprendido antes do fit
    modelo = train.build_model()

    with pytest.raises(NotFittedError):
        check_is_fitted(modelo)
    assert modelo.named_steps["model"].C == train.C_CAMPEAO


def test_artefato_guarda_pipeline_e_limiar(artefato):
    assert set(artefato) == {"pipeline", "limiar", "sklearn_version"}
    assert 0 < artefato["limiar"] < 1
    assert artefato["sklearn_version"] == sklearn.__version__
    check_is_fitted(artefato["pipeline"])


def test_limiar_sinaliza_a_capacidade_do_negocio(artefato, df_real):
    # O limiar deve separar os TOP_K clientes de maior risco
    X, _ = split_features_target(df_real)
    proba = artefato["pipeline"].predict_proba(X)[:, 1]
    sinalizados = (proba >= artefato["limiar"]).mean()

    assert sinalizados == pytest.approx(TOP_K, abs=0.03)
