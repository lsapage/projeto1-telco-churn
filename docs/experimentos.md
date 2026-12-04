# Registro de experimentos

Registro dos modelos testados, todos avaliados com o mesmo protocolo para que a comparação seja justa. Cada novo modelo acrescenta uma linha na tabela e uma seção com o que foi observado.

## Protocolo de avaliação
- Dados: 7.043 clientes após a limpeza, com 18 features (3 numéricas e 15 categóricas) e 26,5% de churn.
- Separação estratificada em 80% treino (5.634 clientes) e 20% teste (1.409), com `random_state=42`. O teste fica reservado para uma única avaliação, do modelo escolhido.
- Validação cruzada estratificada com 5 folds no treino, os mesmos para todos os modelos. O pré-processamento faz parte do pipeline e é ajustado apenas com o treino de cada fold.
- Métricas: AUC-ROC (média e desvio entre os folds) como critério principal; recall, precision e receita capturada nos 20% de maior risco, calculados com previsões feitas por modelos que não viram aquele cliente. A referência é uma lista sorteada do mesmo tamanho, que captura cerca de 20% dos churners e da receita em risco (ver [ML Canvas](ml_canvas.md)).
- Tuning por `GridSearchCV`, com os mesmos folds e a AUC como critério. Como os mesmos folds escolhem e medem, a AUC da busca é levemente otimista; a estimativa final vem do teste.

## Comparação dos modelos (validação cruzada no treino)

| Modelo | Notebook | AUC média | AUC desvio | Recall @20% | Precision @20% | Receita @20% |
|---|---|---|---|---|---|---|
| Dummy (taxa média) | `02_baseline` | 0,500 | 0,000 | 0,193 | 0,256 | 0,200 |
| Regressão Logística (baseline) | `02_baseline` | 0,859 | 0,013 | 0,527 | 0,699 | 0,576 |
| Random Forest (padrão) | `03_modelagem` | 0,838 | 0,010 | 0,491 | 0,651 | 0,524 |
| MLP (padrão) | `03_modelagem` | 0,855 | 0,011 | 0,520 | 0,689 | 0,573 |
| Regressão Logística ajustada (escolhida) | `04_tuning` | 0,859 | 0,013 | 0,528 | 0,700 | 0,576 |
| Random Forest ajustado | `04_tuning` | 0,861 | 0,011 | 0,505 | 0,670 | 0,548 |
| Gradient Boosting ajustado | `04_tuning` | 0,863 | 0,009 | 0,516 | 0,685 | 0,562 |

## Observações por modelo

### Dummy
Atribui a todos os clientes a taxa média de churn do treino. Confirma a referência de uma lista sem critério: AUC de 0,5 e cerca de 20% dos churners e da receita.

### Regressão Logística (baseline)
Com hiperparâmetros padrão, a AUC ficou estável entre os folds (0,838 a 0,873). Nos 20% de maior risco, 70% dos clientes da lista de fato cancelaram, e a lista concentrou 58% da receita em risco, quase três vezes o resultado de uma lista sem critério.

Os maiores pesos indicam que dependentes, mais tempo de casa, ausência de internet e contrato de dois anos reduzem o churn, enquanto fibra ótica e contrato mensal o aumentam. Como `Total Charges` e `Tenure Months` são correlacionadas, os pesos indicam tendências, não causas.

### Random Forest (padrão)
Sem limite de profundidade, as árvores decoraram o treino (AUC de 1,000 no treino contra 0,838 na validação), e o modelo ficou abaixo do baseline em todas as métricas. As variáveis mais importantes foram as numéricas (cobranças e tempo de casa), seguidas de contrato mensal, fibra ótica e pagamento por cheque eletrônico. É candidato a tuning, limitando a profundidade e o tamanho das folhas.

### MLP (padrão)
Uma camada oculta com 100 neurônios e parada antecipada (`early_stopping`). Quase não houve diferença entre treino e validação, e o resultado empatou com o baseline: AUC de 0,855 contra 0,859, diferença menor que o desvio entre folds. Ficou fora do tuning por não apresentar overfitting e por ser a família mais cara de ajustar, com o menor ganho esperado.

### Regressão Logística (tuning)
Busca no parâmetro de regularização `C`, de 0,001 a 100. A partir de `C=0.1` a AUC se estabiliza em 0,859; regularizar mais piora o resultado. O melhor valor foi `C=10`, praticamente igual ao padrão (`C=1`): o modelo padrão já estava no melhor ponto da família.

### Random Forest (tuning)
Busca na profundidade máxima, no tamanho mínimo das folhas e na fração de variáveis por divisão, com 200 árvores. O melhor ajuste (`max_depth=6`, `min_samples_leaf=10`, `max_features=0.5`) reduziu a diferença entre treino e validação de 0,162 para 0,025 e chegou a uma AUC de 0,861, 0,002 acima da Regressão Logística. Nos 20% de maior risco, porém, capturou menos receita (54,8% contra 57,6%), e na comparação fold a fold venceu em 3 de 5.

### Gradient Boosting (exploração complementar)
Incluído por ser a família que costuma ter os melhores resultados em dados tabulares (`HistGradientBoostingClassifier`). Com os valores padrão também decorou o treino. O melhor ajuste usou árvores rasas (profundidade 3), taxa de aprendizado de 0,03 e 300 iterações, com AUC de 0,863.

As seis melhores combinações tinham profundidade 3, o que indica que o sinal de churn neste dataset é basicamente aditivo, justamente o que a Regressão Logística modela. Assim como o Random Forest, superou a Regressão Logística na AUC (por 0,004), mas capturou menos receita no topo da lista (56,2%) e venceu em 3 de 5 folds.

## Escolha do modelo antes do tuning
A Regressão Logística teve a maior AUC média. A MLP ficou empatada dentro da variação entre folds, mas é mais complexa e menos explicável; o Random Forest padrão perdeu por overfitting.

## Escolha do modelo após o tuning
Modelo escolhido: Regressão Logística com `C=10`.

Critério: maior AUC média na validação cruzada. Quando a diferença é menor que o desvio entre folds, desempata a receita capturada nos 20% de maior risco e, persistindo o empate, vale o modelo mais simples.

Pelo critério inicial, apenas a maior AUC média, o Gradient Boosting seria escolhido, por uma vantagem de 0,004, menor que a variação entre folds (0,013). O desempate pela receita foi incluído depois do tuning, ainda na validação cruzada e antes de qualquer uso do teste, porque a AUC mede a ordenação da base inteira, enquanto a ação de retenção acontece só no topo da lista. Nesse ponto, a Regressão Logística captura mais receita (57,6% contra 56,2% e 54,8%) e ainda é o modelo mais simples de explicar.

Três famílias diferentes chegando ao mesmo patamar de AUC (0,859 a 0,863) indicam que o limite está nos dados, não no algoritmo.

## Avaliação final no teste
Realizada uma única vez, com o modelo escolhido treinado em todo o conjunto de treino. Os clientes do teste não participaram do tuning, da escolha do modelo nem do cálculo do limiar.

| Métrica | Validação cruzada | Teste |
|---|---|---|
| AUC | 0,859 | 0,848 |
| Recall @20% | 0,528 | 0,505 |
| Precision @20% | 0,700 | 0,670 |
| Receita @20% | 0,576 | 0,548 |

Em números: dos 1.409 clientes do teste, 374 cancelaram. A lista do modelo, com os 282 clientes de maior risco (20%), contém 189 deles; uma lista sorteada do mesmo tamanho conteria cerca de 75.

A AUC no teste ficou 0,011 abaixo da validação cruzada, dentro da variação entre folds, o que confirma a estimativa. O limiar de decisão e a matriz de confusão estão no [Model Card](model_card.md).

## Ambiente
Python 3.12, scikit-learn 1.9.1 e pandas 3.1.1. Os resultados podem ser reproduzidos executando os notebooks, com a semente fixada em `config.py` (`SEED = 42`).
