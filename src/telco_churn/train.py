"""Treina o modelo campeão e salva o pipeline junto com o limiar de decisão.

Reproduz a escolha registrada em docs/experimentos.md (notebook 04_tuning):
Regressão Logística com C=10, ajustada só no treino.

Uso: uv run task train
"""

import joblib
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from telco_churn.config import MODEL_PATH, SEED, TOP_K
from telco_churn.data import clean, load_raw, split_features_target
from telco_churn.features import build_preprocessor

# Regularização escolhida pela busca em validação cruzada (docs/experimentos.md)
C_CAMPEAO = 10


def build_model() -> Pipeline:
    """Cria o pipeline campeão ainda não ajustado: pré-processamento + modelo."""
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "model",
                LogisticRegression(C=C_CAMPEAO, max_iter=1000, random_state=SEED),
            ),
        ]
    )


def compute_threshold(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """Probabilidade a partir da qual o cliente entra na lista de retenção.

    Cada cliente do treino recebe uma probabilidade de um modelo que não o viu
    (validação cruzada); o limiar é o valor que deixa a fração TOP_K acima dele.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    return float(pd.Series(proba).quantile(1 - TOP_K))


def main() -> None:
    X, y = split_features_target(clean(load_raw()))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    model = build_model()
    limiar = compute_threshold(model, X_train, y_train)
    model.fit(X_train, y_train)

    # Conferência: deve repetir a avaliação final do notebook 04 (AUC 0,848)
    proba_teste = model.predict_proba(X_test)[:, 1]
    print(f"AUC no teste: {roc_auc_score(y_test, proba_teste):.3f}")
    print(f"limiar: {limiar:.3f}")

    # Modelo e limiar no mesmo arquivo, para nunca ficarem dessincronizados
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "pipeline": model,
            "limiar": limiar,
            "sklearn_version": sklearn.__version__,
        },
        MODEL_PATH,
    )
    print(f"modelo salvo em {MODEL_PATH.relative_to(MODEL_PATH.parents[1])}")


if __name__ == "__main__":
    main()
