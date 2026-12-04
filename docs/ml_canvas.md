# ML Canvas: previsão de churn (Telco)

Planejamento do projeto antes da modelagem, na etapa de entendimento do negócio do CRISP-DM: o problema, a decisão que o modelo apoia e como o resultado será medido.

## 1. Problema e proposta de valor
A operadora perdeu 26,5% dos clientes no último trimestre e não tem um critério para decidir em quem concentrar as ações de retenção. A proposta é estimar a probabilidade de cancelamento de cada cliente e ordenar a base do maior para o menor risco. Com isso, o time de retenção passa a trabalhar com uma lista priorizada em vez de abordar clientes ao acaso, e a mesma capacidade operacional alcança uma parcela maior da receita em risco.

## 2. Envolvidos
| Papel | Quem | Envolvimento |
|---|---|---|
| Patrocinador | Diretoria comercial | Aprova o projeto e acompanha a perda de receita por churn |
| Usuário da previsão | Time de retenção / CRM | Recebe a lista e executa as campanhas |
| Especialistas | Marketing e atendimento | Validam as variáveis e definem as ofertas de retenção |
| Dados e conformidade | TI, faturamento e jurídico | Fornecem os dados e garantem o uso conforme a LGPD |

## 3. Tarefa de ML
Classificação binária supervisionada, com alvo `Churn Value` (1 = cancelou no trimestre). A saída usada é a probabilidade de cancelamento, que serve para ordenar os clientes. A Regressão Logística é a linha de base a ser superada; um modelo que atribui a todos a taxa média de churn serve como piso.

## 4. Decisão apoiada
Como premissa do projeto, considera-se que a operação consegue abordar cerca de 20% da base por ciclo (aproximadamente 1.400 clientes). Esse valor não vem dos dados: é uma hipótese de capacidade, definida próxima da taxa de churn observada, e deve ser validada com o time de retenção. Se a capacidade real for outra, o modelo continua o mesmo; muda apenas o limiar que define quem entra na lista.

Os clientes de maior probabilidade, dentro dessa capacidade, entram na campanha. O modelo indica quem priorizar; o tipo de ação (contato, oferta ou desconto) fica a cargo do time de retenção. A lista é gerada a cada ciclo de campanha, e a consulta de um cliente específico pode ser feita sob demanda.

## 5. Dados
Base IBM Telco Customer Churn, versão estendida: 7.043 clientes da Califórnia e 33 colunas, referentes a um trimestre. Em produção, a hipótese é consolidar cadastro, contratos e faturamento ao fim de cada trimestre e observar o cancelamento no trimestre seguinte.

## 6. Features
As candidatas cobrem quatro grupos: perfil do cliente (idoso, parceiro, dependentes), relacionamento (tempo de casa, tipo de contrato, forma de pagamento, fatura digital), serviços contratados (telefone, internet e adicionais) e cobranças (mensal e total).

| Fica de fora | Motivo |
|---|---|
| `Churn Label`, `Churn Reason`, `Churn Score` | Vazamento: são o próprio alvo, consequência dele ou saída de outro modelo |
| `CustomerID`, `Count`, `Country`, `State`, `Lat Long` | Identificador, valores constantes ou informação repetida |
| `CLTV` | Estimativa da própria empresa, não comportamento do cliente |
| `City`, `Zip Code`, `Latitude`, `Longitude` | Avaliadas na EDA; descartadas pelo risco de o modelo decorar localidades |
| `Gender` | Avaliado na EDA, sem relação com o churn; mantido apenas para a auditoria de fairness |

## 7. Avaliação offline
A acurácia não serve como métrica principal: com 26,5% de churn, um modelo que prevê que ninguém cancela acerta 73,5% e não encontra nenhum cliente em risco.

| Métrica | Uso |
|---|---|
| AUC-ROC | Principal. Compara os modelos pela qualidade da ordenação, sem depender de limiar |
| Recall e precision nos 20% de maior risco | Qualidade da lista de retenção |
| Receita capturada nos 20% de maior risco | Métrica de negócio: fração da receita mensal dos clientes que cancelaram que está na lista |

Como referência, se os 1.409 clientes da campanha (20% da base) fossem sorteados, todos teriam a mesma chance de entrar na lista. A lista receberia, então, cerca de 20% de cada grupo: dos 1.869 clientes que cancelaram, aproximadamente 374 estariam nela, e o mesmo vale para a receita em risco. Na prática, só 1 em cada 4 clientes abordados de fato cancelaria. O modelo agrega valor na medida em que supera esse sorteio.

A separação entre treino e teste é estratificada, a escolha do modelo e dos hiperparâmetros é feita por validação cruzada no treino, e o teste é usado uma única vez, no modelo final.

## 8. Implantação
O pipeline completo (pré-processamento e modelo) é salvo junto com o limiar de decisão e servido por uma API FastAPI, com os endpoints `/health` e `/predict`.

## 9. Monitoramento e riscos
- Acompanhar a cada ciclo a distribuição das variáveis, a taxa real de churn, a AUC e a receita capturada, à medida que os resultados reais chegam.
- Retreinar o modelo se as métricas caírem de forma consistente ou se o perfil da base mudar (novos planos, preços ou concorrência).
- Usar os dados apenas para retenção, com acesso restrito, conforme a LGPD.
- Comparar o desempenho entre gêneros e entre idosos e não idosos, para evitar tratamento desigual.
- Considerar que os dados vêm de uma única região e de um único trimestre.
