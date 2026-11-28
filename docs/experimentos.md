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
- **Tuning:** `GridSearchCV` com os mesmos folds e `scoring="roc_auc"`; o pipeline inteiro é retreinado em cada fold. A AUC da busca é levemente otimista (os mesmos folds escolhem e medem), por isso a estimativa final vem do teste.

## Comparação dos modelos (validação cruzada no treino)

| Modelo | Notebook | AUC média | AUC desvio | recall @20% | precision @20% | receita @20% |
|---|---|---|---|---|---|---|
| Dummy (`strategy="prior"`) | `02_baseline` | 0,500 | 0,000 | 0,193 | 0,256 | 0,200 |
| Regressão Logística (baseline) | `02_baseline` | 0,859 | 0,013 | 0,527 | 0,699 | **0,576** |
| Random Forest (padrão) | `03_modelagem` | 0,838 | 0,010 | 0,491 | 0,651 | 0,524 |
| MLP (padrão, `early_stopping`) | `03_modelagem` | 0,855 | 0,011 | 0,520 | 0,689 | 0,573 |
| **Regressão Logística ajustada (`C=10`) — campeã** | `04_tuning` | 0,859 | 0,013 | **0,528** | **0,700** | **0,576** |
| Random Forest ajustado | `04_tuning` | 0,861 | 0,011 | 0,505 | 0,670 | 0,548 |
| Gradient Boosting ajustado (exploração complementar) | `04_tuning` | **0,863** | 0,009 | 0,516 | 0,685 | 0,562 |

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
- Fica fora do tuning: já não decorava o treino, e ajustar a rede é o mais caro com o menor ganho esperado.

### Regressão Logística — tuning
- Grade: `C` em 0,001 · 0,01 · 0,1 · 1 · 10 · 100 (6 combinações × 5 folds).
- AUC de validação: 0,844 · 0,853 · 0,859 · 0,859 · 0,859 · 0,859. Do `C=0.1` em diante a curva fica num platô; regularizar mais (C pequeno) piora.
- Melhor: `C=10`, AUC 0,8593 contra 0,8591 do padrão (`C=1`). O padrão já estava no melhor da família.

### Random Forest — tuning
- `n_estimators=200` fixo (mais árvores não causam overfitting, só estabilizam a média). Grade: `max_depth` em 6 · 10 · `None`; `min_samples_leaf` em 1 · 10 · 30; `max_features` em `"sqrt"` · 0,5 (18 combinações × 5 folds, cerca de 2 minutos).
- Melhor: `max_depth=6`, `min_samples_leaf=10`, `max_features=0.5`. AUC 0,861; diferença treino × validação de 0,025 (era 0,162).
- As piores combinações são as de folhas com 1 cliente sem limite de profundidade (a configuração padrão): AUC de 0,837 a 0,839, treino 0,9999.
- Supera a Regressão Logística na AUC por 0,002, mas perde no top 20%: 54,8% da receita em risco contra 57,6%. Fold a fold, ganha em 3 e perde em 2 (diferenças de −0,009 a +0,008; desvio da diferença de 0,007).

### Gradient Boosting — exploração complementar
- Incluído para testar a família de árvores que costuma ter os melhores resultados em dados tabulares: `HistGradientBoostingClassifier(random_state=42)`, árvores treinadas em sequência, cada uma corrigindo os erros das anteriores.
- Com hiperparâmetros padrão, também decora o treino: AUC de 0,964 no treino e 0,850 na validação.
- Grade: `learning_rate` em 0,03 · 0,1; `max_iter` em 100 · 300; `max_depth` em 3 · `None`; `min_samples_leaf` em 20 · 50 · 100 (24 combinações × 5 folds, cerca de 1 minuto).
- Melhor: `learning_rate=0.03`, `max_iter=300`, `max_depth=3`, `min_samples_leaf=20`. AUC 0,863; diferença treino × validação de 0,026.
- **As 6 melhores combinações usam árvores de profundidade 3**, e as piores são as sem limite de profundidade com taxa de 0,1 e 300 árvores (AUC de 0,839 a 0,842, treino até 0,995). Árvores rasas capturam efeitos simples que se somam, com poucas interações: o sinal do churn neste dataset é basicamente aditivo, que é o que a Regressão Logística modela.
- Supera a Regressão Logística na AUC por 0,004, mas perde no top 20%: 56,2% da receita em risco contra 57,6%. Fold a fold, ganha em 3 e perde em 2 (diferenças de −0,004 a +0,011; desvio da diferença de 0,006). Foi escolhido entre 24 combinações (a Regressão Logística entre 6), o que favorece a sua média.

## Escolha do campeão (antes do tuning)
**Regressão Logística**, pela maior AUC média na validação cruzada. A MLP fica estatisticamente empatada, mas é mais complexa e menos explicável; o Random Forest padrão perde por overfitting.

## Escolha do campeão (depois do tuning)
**Regressão Logística com `C=10`.**

Regra: maior AUC média na validação cruzada; se a diferença for menor que o desvio entre folds, desempata a receita @20% e, persistindo o empate, o modelo mais simples.

A regra original (só a maior AUC média) apontaria o Gradient Boosting ajustado (vantagem de 0,004) ou, sem ele, o Random Forest ajustado (0,002), as duas menores que a variação entre folds. Ela foi completada depois de ver os resultados do tuning, ainda na validação cruzada e antes de qualquer uso do teste: a AUC mede a ordenação da base inteira, e o negócio age só no topo da lista, onde a Regressão Logística captura mais receita em risco (57,6% contra 56,2% e 54,8%). Também é o modelo mais simples e explicável. Três famílias diferentes chegando ao mesmo patamar (0,859 a 0,863) indicam que o limite está nos dados, não no modelo.

## Avaliação final no teste
Feita uma única vez, com o campeão treinado no treino inteiro (`04_tuning`, seção 9). Os 1.409 clientes do teste não participaram do tuning, da escolha do campeão nem do limiar.

| Métrica | Validação cruzada | Teste |
|---|---|---|
| AUC | 0,859 | 0,848 |
| recall @20% | 0,528 | 0,505 |
| precision @20% | 0,700 | 0,670 |
| receita @20% | 0,576 | 0,548 |

- A AUC no teste fica 0,011 abaixo da validação cruzada, dentro da variação entre folds (± 0,013): a estimativa se confirma.
- **Limiar de 0,551:** probabilidade a partir da qual estão os 20% de maior risco nas predições fora-do-fold do treino. Aplicado ao teste, sinaliza 20,1% dos clientes.
- Na classe churn, com o limiar: **precision 0,671, recall 0,508, F1 0,578**.

| | previsto: fica | previsto: churn |
|---|---|---|
| **real: fica** | 942 | 93 |
| **real: churn** | 184 | 190 |

- A lista de retenção encontra metade dos churners e 55% da receita em risco, cerca de 2,7 vezes uma lista sem critério. Os 184 churners fora da lista são o custo da capacidade de 20%.

## Ambiente
Python 3.12, scikit-learn 1.9.1, pandas 3.1.1. Resultados reproduzíveis rodando os notebooks com as seeds fixadas em `config.py` (`SEED = 42`).
