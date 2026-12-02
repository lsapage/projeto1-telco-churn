# Model Card: previsão de churn (Telco)

Documentação do modelo no formato de Model Card (Google): o que o modelo faz, para quem, como foi avaliado, onde funciona pior e o que cuidar ao usá-lo.
Detalhes dos experimentos em [`experimentos.md`](experimentos.md); contexto de negócio em [`ml_canvas.md`](ml_canvas.md).

## 1. Detalhes do modelo
| | |
|---|---|
| Nome | `telco-churn` 0.1.0 |
| Tipo | Regressão Logística (`C=10`) dentro de um `Pipeline` do scikit-learn com o pré-processamento |
| Saída | probabilidade de cancelamento e a marcação `lista_retencao` (probabilidade ≥ limiar de 0,551) |
| Artefato | `models/churn_model.joblib`: pipeline + limiar + versão do scikit-learn, gerado por `uv run task train` |
| Serviço | API FastAPI (`src/telco_churn/api/`): `POST /predict` avalia um cliente por requisição; `GET /health` indica se o modelo foi carregado |
| Treino | 5.634 clientes (80% da base), `random_state=42` |
| Ambiente | Python 3.12, scikit-learn 1.9.1, pandas 3.1.1 |
| Responsável | Leonardo (Tech Challenge Fase 1, FIAP — Machine Learning Engineering) |

**Por que a Regressão Logística:** empatou com Random Forest e Gradient Boosting na AUC (diferenças menores que a variação entre folds), capturou mais receita em risco no top 20% e é o modelo mais simples de explicar. Regra de escolha em `experimentos.md`.

## 2. Uso pretendido
- **Uso:** priorizar os clientes da campanha de retenção. A operação atende 20% da base por ciclo; o modelo indica quais 20% concentram o maior risco.
- **Usuário:** time de retenção / CRM.
- **A ação é benéfica:** contato, oferta ou desconto, definida pelo negócio. O modelo decide **quem** priorizar, não **como** abordar.
- **Fora do escopo:**
  - decisões que prejudiquem o cliente (negar serviço, piorar condições, cobrar mais de quem tem risco alto);
  - explicar por que um cliente específico vai cancelar (os pesos mostram tendências, não causas);
  - bases de outras operadoras, regiões ou períodos sem nova avaliação.

## 3. Dados
- **Fonte:** IBM Telco Customer Churn, versão estendida: 7.043 clientes da Califórnia, um trimestre, 26,5% de churn. Dados fictícios, públicos.
- **Separação:** 80% treino × 20% teste (1.409), estratificada. O teste só foi usado uma vez, na avaliação final.
- **Features (18):** tempo de casa e cobranças (3 numéricas); perfil, serviços contratados, contrato e forma de pagamento (15 categóricas).
- **Fora das features:**
  - vazamento: `Churn Label`, `Churn Reason`, `Churn Score` (são o alvo, consequência dele ou saída de outro modelo);
  - sem informação: identificador e colunas constantes;
  - geografia (`City`, `Zip Code`, coordenadas): risco de decorar localidades;
  - `CLTV`: estimativa corporativa, fora do escopo;
  - `Gender`: sem sinal na EDA; mantido só para a auditoria da seção 6.
- **Pré-processamento:** regras de negócio fixas em `clean()` (`Total Charges` em branco vira 0 para clientes com 0 meses; "No internet service" e "No phone service" viram "No"); imputação, one-hot e padronização no `ColumnTransformer`, ajustados só no treino.

## 4. Métricas
- **AUC-ROC:** capacidade de ordenar a base do maior para o menor risco (métrica técnica principal).
- **recall e precision @20%:** qualidade da lista de retenção.
- **receita @20%:** % da receita mensal em risco (`Monthly Charges` de quem cancelou) que está na lista. Métrica de negócio; uma lista sem critério captura cerca de 20%.
- **Com o limiar:** precision, recall e F1 na classe churn, e a matriz de confusão.

## 5. Desempenho
| Métrica | Validação cruzada (treino) | Teste |
|---|---|---|
| AUC | 0,859 ± 0,013 | 0,848 |
| recall @20% | 0,528 | 0,505 |
| precision @20% | 0,700 | 0,670 |
| receita @20% | 0,576 | 0,548 |

- **Limiar de 0,551:** separa os 20% de maior risco nas predições fora-do-fold do treino. No teste, sinaliza 20,1% dos clientes.
- **Com o limiar (teste):** precision 0,671, recall 0,508, F1 0,578.

| | previsto: fica | previsto: churn |
|---|---|---|
| **real: fica** | 942 | 93 |
| **real: churn** | 184 | 190 |

De cada 10 clientes na lista, 7 cancelariam. A lista encontra metade dos churners e 55% da receita em risco, cerca de 2,7 vezes uma lista sem critério.

## 6. Fairness
Desempenho do modelo em dois grupos sensíveis no teste, com o mesmo limiar para todos (`04_tuning`, seção 10).
Os grupos são pequenos (222 idosos; cerca de 190 churners por gênero), então diferenças de poucos pontos podem ser acaso.

- **Sinalizados:** fração do grupo que entra na lista de retenção.
- **Precision:** dos sinalizados, quantos de fato cancelariam.
- **Recall:** dos que cancelariam, quantos o modelo encontrou (os outros ficam sem a oferta).

| Grupo | Clientes | Churn real | Sinalizados | Precision | Recall |
|---|---|---|---|---|---|
| Feminino | 687 | 28,1% | 19,4% | 0,677 | 0,466 |
| Masculino | 722 | 25,1% | 20,8% | 0,667 | 0,552 |
| Não idoso | 1.187 | 23,3% | 17,1% | 0,665 | 0,489 |
| Idoso | 222 | 44,1% | 36,0% | 0,688 | 0,561 |

**Gênero (`Gender`, fora das features).** Sinalização e precision praticamente iguais. O recall das mulheres é menor (0,47 contra 0,55), mas com cerca de 190 churners por grupo a diferença pode ser acaso. Fica como ponto de monitoramento: se se confirmar com mais dados, mulheres que cancelariam estariam perdendo a oferta de retenção com mais frequência. Tirar `Gender` das features não garante tratamento igual (outras variáveis podem carregar a mesma informação); por isso a auditoria.

**Idosos (`Senior Citizen`, usado como feature).** São sinalizados no dobro porque cancelam quase no dobro, e a precision é a mesma: quando o modelo sinaliza um idoso, acerta tanto quanto nos demais. **O modelo quase não usa o atributo:** o peso de `Senior Citizen_Yes` é 0,02, enquanto os maiores passam de 1. O risco maior vem do perfil de contratação: mais contrato mês a mês (71% contra 52%) e mais fibra ótica (74% contra 38%). Como a ação de retenção é benéfica, sinalizar mais idosos significa oferecer mais a quem tem mais risco; se a ação mudar para algo restritivo, o uso do modelo precisa ser revisto.

## 7. Limitações
- **Uma foto de um trimestre:** sem validação temporal. O comportamento dos clientes e as ofertas da concorrência mudam; o desempenho em produção pode ser menor.
- **Dados fictícios de uma única região** (Califórnia).
- **Receita de um mês:** a métrica de negócio usa `Monthly Charges`, não o valor do cliente ao longo do tempo.
- **Categoria desconhecida vira zeros:** um valor novo numa variável categórica é tratado como ausência (nas variáveis Yes/No, equivale a "No"), com um aviso no log. A previsão continua, mas fica menos confiável.
- **Teto dos dados:** três famílias de modelos chegaram ao mesmo patamar de AUC (0,859 a 0,863); ganhos maiores dependem de novas variáveis (uso, atendimento, reclamações), não de outro algoritmo.
- **Ajustado só no treino:** o modelo salvo é o avaliado (5.634 clientes), sem reajuste com o teste.
- **Pesos não são causas:** variáveis correlacionadas (`Total Charges` × `Tenure Months`) dividem o efeito entre si.

## 8. Considerações éticas
- **Dados pessoais:** perfil e cobrança de clientes estão sujeitos à LGPD; o uso para retenção precisa de base legal definida com o jurídico/DPO.
- **Atributos sensíveis:** `Gender` fica fora das features; `Senior Citizen` entra, mas com peso quase nulo. Os dois são auditados a cada novo modelo.
- **Revisão humana:** a lista orienta a priorização; a escolha da ação e do canal fica com o time de retenção.

## 9. Recomendações
- **Monitorar em produção:** taxa de sinalizados, distribuição das probabilidades e, no log da API, tempo de resposta e pedidos recusados (422: campo ausente, tipo errado ou categoria desconhecida); quando o resultado real chegar (quem cancelou), recalcular AUC, receita @20% e a tabela de fairness.
- **Revisar o limiar** se a capacidade da operação mudar (o limiar só vale para 20%) e a cada novo modelo (ele é recalculado pelo `train.py`).
- **Retreinar** com dados mais recentes e, na versão de produção, com a base inteira (treino + teste), mantendo a avaliação anterior como referência.
- **Fairness:** acompanhar o recall por gênero; se a diferença se confirmar, avaliar mitigação (por exemplo, com Fairlearn).
- **Evolução da API:** autenticação por API Key ou JWT, rate limiting e segredos em variáveis de ambiente.

## 10. Como reproduzir
```bash
uv sync
uv run task train    # recria models/churn_model.joblib (AUC 0,848, limiar 0,551)
uv run task check    # ruff + testes
uv run task api      # serve o modelo em http://127.0.0.1:8000 (documentação em /docs)
```
