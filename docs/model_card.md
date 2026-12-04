# Model Card: previsão de churn (Telco)

Descrição do modelo final: o que faz, como foi avaliado, quais são seus limites e que cuidados exige no uso. O contexto de negócio está no [ML Canvas](ml_canvas.md), e a comparação entre modelos, em [Experimentos](experimentos.md).

## 1. Detalhes do modelo
| | |
|---|---|
| Nome | `telco-churn` 0.1.0 |
| Tipo | Regressão Logística (`C=10`) em um `Pipeline` do scikit-learn, junto com o pré-processamento |
| Saída | Probabilidade de cancelamento e a indicação `lista_retencao`, verdadeira quando a probabilidade é maior ou igual ao limiar de 0,551 |
| Artefato | `models/churn_model.joblib`, com o pipeline, o limiar e a versão do scikit-learn; gerado por `uv run task train` |
| Serviço | API FastAPI: `POST /predict` avalia um cliente por requisição e `GET /health` informa se o modelo foi carregado |
| Treino | 5.634 clientes (80% da base), `random_state=42` |
| Ambiente | Python 3.12, scikit-learn 1.9.1, pandas 3.1.1 |
| Responsável | Leonardo Sapage, Tech Challenge da Fase 1 da pós-graduação em Machine Learning Engineering (FIAP) |

A Regressão Logística foi escolhida porque ficou praticamente empatada com Random Forest e Gradient Boosting em AUC, mas capturou mais receita em risco entre os 20% de maior risco, além de ser o modelo mais simples de explicar. O critério de escolha está em Experimentos.

## 2. Uso pretendido
O modelo serve para priorizar os clientes da campanha de retenção. Com a capacidade assumida de abordar 20% da base por ciclo (premissa definida no ML Canvas), ele indica quais clientes concentram o maior risco. O usuário é o time de retenção, e a ação prevista é benéfica ao cliente (contato, oferta ou desconto): o modelo define quem priorizar, não como abordar.

Fora do escopo:
- decisões que prejudiquem o cliente, como negar serviço, piorar condições ou cobrar mais de quem tem risco alto;
- explicar por que um cliente específico vai cancelar, já que os pesos mostram tendências, não causas;
- uso em outras operadoras, regiões ou períodos sem uma nova avaliação.

## 3. Dados
Base IBM Telco Customer Churn, versão estendida: 7.043 clientes da Califórnia em um trimestre, com 26,5% de churn. São dados fictícios e públicos. A separação é estratificada, com 80% para treino e 20% (1.409 clientes) para teste, usado uma única vez, na avaliação final.

O modelo usa 18 features: tempo de casa e cobranças (3 numéricas) e perfil, serviços, contrato e forma de pagamento (15 categóricas). As colunas excluídas e os motivos estão no ML Canvas. `Gender` fica fora das features, mas é mantido para a auditoria de fairness (seção 5).

O pré-processamento tem duas etapas. Na limpeza, regras fixas de negócio: cobrança total em branco vira 0 para clientes sem meses de contrato, e "No internet service" e "No phone service" viram "No". Dentro do pipeline, imputação, one-hot e padronização, ajustadas apenas com o treino.

## 4. Métricas e desempenho
A AUC-ROC é a métrica técnica principal. Recall, precision e receita capturada nos 20% de maior risco avaliam a lista de retenção; com o limiar aplicado, são reportados precision, recall, F1 e matriz de confusão na classe churn. As definições estão no ML Canvas.

| Métrica | Validação cruzada (treino) | Teste |
|---|---|---|
| AUC | 0,859 ± 0,013 | 0,848 |
| Recall @20% | 0,528 | 0,505 |
| Precision @20% | 0,700 | 0,670 |
| Receita @20% | 0,576 | 0,548 |

O limiar de 0,551 é a probabilidade a partir da qual estão os 20% de maior risco nas previsões do treino feitas na validação cruzada. Aplicado ao teste, ele sinaliza 20,1% dos clientes, com precision de 0,671, recall de 0,508 e F1 de 0,578 na classe churn.

| | Previsto: fica | Previsto: cancela |
|---|---|---|
| Real: fica | 942 | 93 |
| Real: cancela | 184 | 190 |

Na prática, de cada 10 clientes da lista, 7 cancelariam. A lista encontra metade dos clientes que cancelaram e 55% da receita em risco, cerca de 2,7 vezes o que um sorteio capturaria.

## 5. Fairness
Desempenho no teste em dois grupos sensíveis, com o mesmo limiar para todos (notebook `04_tuning`, seção 10). Os grupos são pequenos (222 idosos; cerca de 190 churners por gênero), então diferenças de poucos pontos podem ser acaso. Na tabela, sinalizados é a fração do grupo que entra na lista; precision indica quantos dos sinalizados de fato cancelariam; recall indica quantos dos que cancelariam foram encontrados.

| Grupo | Clientes | Churn real | Sinalizados | Precision | Recall |
|---|---|---|---|---|---|
| Feminino | 687 | 28,1% | 19,4% | 0,677 | 0,466 |
| Masculino | 722 | 25,1% | 20,8% | 0,667 | 0,552 |
| Não idoso | 1.187 | 23,3% | 17,1% | 0,665 | 0,489 |
| Idoso | 222 | 44,1% | 36,0% | 0,688 | 0,561 |

Gênero: a sinalização e a precision são praticamente iguais entre os grupos. O recall das mulheres é menor (0,47 contra 0,55), mas, com cerca de 190 churners por grupo, a diferença pode ser acaso. O ponto fica em monitoramento: se a diferença se confirmar, mulheres que cancelariam estariam recebendo menos ofertas de retenção. Retirar `Gender` das features não garante tratamento igual, porque outras variáveis podem carregar a mesma informação; por isso a auditoria.

Idosos: são sinalizados quase no dobro porque cancelam quase no dobro, e a precision é a mesma dos demais. O modelo quase não usa o atributo (peso de 0,02 para `Senior Citizen_Yes`, enquanto os maiores passam de 1). O risco maior vem do perfil de contratação, com mais contrato mensal (71% contra 52%) e mais fibra ótica (74% contra 38%). Como a ação é benéfica, sinalizar mais idosos significa oferecer mais a quem tem mais risco; se a ação passar a ser restritiva, o uso do modelo precisa ser revisto.

## 6. Limitações
- Os dados são fictícios, de uma única região e de um único trimestre, sem validação temporal; o desempenho em produção pode ser menor.
- A métrica de negócio usa a cobrança mensal, não o valor do cliente ao longo do tempo.
- Uma categoria nunca vista é tratada como ausência (nas variáveis Yes/No, equivale a "No"), com aviso no log. A previsão continua, mas fica menos confiável.
- Três famílias de modelos chegaram ao mesmo patamar de AUC (0,859 a 0,863); ganhos maiores dependem de novas variáveis, como uso, atendimento e reclamações, e não de outro algoritmo.
- O modelo salvo foi treinado apenas com o conjunto de treino, o mesmo que foi avaliado no teste.
- Variáveis correlacionadas, como cobrança total e tempo de casa, dividem o efeito entre si, então os pesos não indicam causas.

## 7. Considerações éticas
- Perfil e cobrança dos clientes são dados pessoais sujeitos à LGPD; o uso para retenção precisa de base legal definida com o jurídico.
- `Gender` fica fora das features, e `Senior Citizen` entra com peso quase nulo; os dois devem ser auditados a cada novo modelo.
- A lista orienta a priorização, mas a escolha da ação e do canal fica com o time de retenção.

## 8. Recomendações
- Monitorar em produção a fração de sinalizados, a distribuição das probabilidades e, no log da API, o tempo de resposta e as requisições recusadas. Quando os cancelamentos reais forem conhecidos, recalcular a AUC, a receita capturada e a tabela de fairness.
- Recalcular o limiar se a capacidade da operação mudar; ele é gerado no treino a partir da capacidade configurada.
- Retreinar com dados mais recentes e, para produção, com a base inteira (treino e teste), mantendo a avaliação atual como referência.
- Acompanhar o recall por gênero e, se a diferença se confirmar, avaliar técnicas de mitigação, como as do Fairlearn.
- Evoluir a API com autenticação, limite de requisições e segredos em variáveis de ambiente.

## 9. Como reproduzir
```bash
uv sync
uv run task train    # recria models/churn_model.joblib (AUC 0,848, limiar 0,551)
uv run task check    # lint, formatação e testes
uv run task api      # serve o modelo em http://127.0.0.1:8000 (documentação em /docs)
```
