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
| Random Forest (padrão) | `03_modelagem` | 0,838 | 0,010 | 0,491 | 0,651 | 0,524 |
| MLP (padrão, `early_stopping`) | `03_modelagem` | 0,855 | 0,011 | 0,520 | 0,689 | 0,573 |

## Observações por modelo

### Dummy
Dá a mesma probabilidade (taxa de churn do treino) a todos os clientes. Confirma a referência de uma lista sem critério: AUC 0,5 e cerca de 20% dos churners e da receita.

### Regressão Logística — baseline
- `LogisticRegression(max_iter=1000, random_state=42)`, hiperparâmetros padrão.
- AUC estável entre os folds (0,838 a 0,873).
- No top 20%, a lista tem 70% de acerto e captura 58% da receita em risco, quase 3 vezes a lista sem critério.
- Pesos mais fortes: dependentes, tempo de casa, sem internet e contrato de 2 anos reduzem o churn; fibra ótica e contrato mês a mês aumentam. Variáveis correlacionadas (`Total Charges` × `Tenure Months`) dividem o efeito, então os pesos indicam tendências, não causas.
- **É o modelo a ser superado** pelos modelos de árvore e MLP.

### Random Forest — hiperparâmetros padrão
- `RandomForestClassifier(random_state=42, n_jobs=-1)`: 100 árvores, sem limite de profundidade.
- **Overfitting**: AUC média de 1,000 nas partes de treino e 0,838 na validação. Sem limite, as árvores crescem até separar cada cliente (profundidade até 29).
- Abaixo do baseline em todas as métricas: no top 20%, 65% de acerto e 52% da receita em risco (contra 58% da Regressão Logística).
- Features mais importantes: `Total Charges`, `Monthly Charges` e `Tenure Months`, seguidas de contrato mês a mês, fibra ótica e boleto eletrônico. A importância por impureza favorece numéricas com muitos valores distintos.
- Candidato natural para tuning (limitar profundidade e tamanho mínimo das folhas).

### MLP — hiperparâmetros padrão
- `MLPClassifier(early_stopping=True, max_iter=1000, random_state=42)`: uma camada oculta com 100 neurônios.
- `early_stopping` separa 10% do treino de cada fold e para quando o resultado ali deixa de melhorar (entre 13 e 39 épocas por fold). Diferença treino × validação de apenas 0,006.
- Empata com o baseline: AUC 0,855 contra 0,859 (diferença menor que o desvio entre folds) e receita @20% de 57% contra 58%.

## Escolha do campeão (antes do tuning)
**Regressão Logística**, pela maior AUC média na validação cruzada. A MLP fica estatisticamente empatada, mas é mais complexa e menos explicável; o Random Forest padrão perde por overfitting.

## Ambiente
Python 3.12, scikit-learn 1.9.1, pandas 3.1.1. Resultados reproduzíveis rodando os notebooks com as seeds fixadas em `config.py` (`SEED = 42`).
