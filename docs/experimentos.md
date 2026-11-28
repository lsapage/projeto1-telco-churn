# Registro de experimentos

Resultados de todos os modelos testados, medidos sempre do mesmo jeito para que a comparação seja justa.
Cada modelo novo acrescenta uma linha na tabela e uma seção com o que foi observado.

## Protocolo de avaliação
- **Dados:** 7.043 clientes após `clean()`; 18 features (3 numéricas, 15 categóricas); alvo `Churn Value` (26,5% de churn).
- **Separação:** 80% treino (5.634) × 20% teste (1.409), estratificada, `random_state=42`. O teste fica reservado para a avaliação final do modelo campeão, uma única vez.
- **Validação cruzada:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` no treino, os mesmos folds para todos os modelos.
- **Pipeline:** `build_preprocessor()` + modelo; o pré-processamento é ajustado só com o treino de cada fold.
- **Métricas:**
  - **AUC-ROC** (média e desvio entre os folds): métrica principal para escolher o campeão.
  - **recall @20%** e **precision @20%**: qualidade da lista de retenção (20% de maior risco).
  - **receita @20%**: % da receita mensal em risco (`Monthly Charges` dos churners) que está na lista. Métrica de negócio.
  - As métricas @20% usam as probabilidades de `cross_val_predict` (cada cliente avaliado pelo modelo que não o viu).
- **Referência:** uma lista sem critério captura cerca de 20% dos churners e 20% da receita em risco.

## Comparação dos modelos (validação cruzada no treino)

| Modelo | Notebook | AUC média | AUC desvio | recall @20% | precision @20% | receita @20% |
|---|---|---|---|---|---|---|
| Dummy (`strategy="prior"`) | `02_baseline` | 0,500 | 0,000 | 0,193 | 0,256 | 0,200 |
| Regressão Logística (baseline) | `02_baseline` | **0,859** | 0,013 | **0,527** | **0,699** | **0,576** |

## Observações por modelo

### Dummy
Dá a mesma probabilidade (taxa de churn do treino) a todos os clientes. Confirma a referência de uma lista sem critério: AUC 0,5 e cerca de 20% dos churners e da receita.

### Regressão Logística — baseline
- `LogisticRegression(max_iter=1000, random_state=42)`, hiperparâmetros padrão.
- AUC estável entre os folds (0,838 a 0,873).
- No top 20%, a lista tem 70% de acerto e captura 58% da receita em risco, quase 3 vezes a lista sem critério.
- Pesos mais fortes: dependentes, tempo de casa, sem internet e contrato de 2 anos reduzem o churn; fibra ótica e contrato mês a mês aumentam. Variáveis correlacionadas (`Total Charges` × `Tenure Months`) dividem o efeito, então os pesos indicam tendências, não causas.
- **É o modelo a ser superado** pelos modelos de árvore e MLP.

## Ambiente
Python 3.12, scikit-learn 1.9.1, pandas 3.1.1. Resultados reproduzíveis rodando os notebooks com as seeds fixadas em `config.py` (`SEED = 42`).
