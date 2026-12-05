# projeto1-telco-churn

[![CI](https://github.com/lsapage/projeto1-telco-churn/actions/workflows/ci.yml/badge.svg)](https://github.com/lsapage/projeto1-telco-churn/actions/workflows/ci.yml)

Tech Challenge da Fase 1 (FIAP — Machine Learning Engineering): pipeline preditivo de churn para uma operadora de telecomunicações, da análise exploratória ao modelo servido via API.

## Contexto
Uma operadora está perdendo clientes em ritmo acelerado (26,5% da base cancelou no trimestre). O time de retenção consegue abordar **20% da base por ciclo**; o modelo indica quais clientes priorizar, ordenando a base do maior para o menor risco de cancelamento.

Problema, stakeholders e métricas de sucesso: [`docs/ml_canvas.md`](docs/ml_canvas.md).

## Resultados
Modelo campeão: **Regressão Logística** (`C=10`) com o pré-processamento no mesmo pipeline do scikit-learn.
Avaliação final no conjunto de teste (1.409 clientes que não participaram de nenhuma escolha):

| Métrica | Teste |
|---|---|
| AUC-ROC | 0,848 |
| Precision no top 20% | 0,670 |
| Recall no top 20% | 0,505 |
| Receita em risco capturada no top 20% | 54,8% (lista sem critério: ~20%) |

- De cada 10 clientes na lista de retenção, 7 cancelariam.
- A lista captura cerca de 2,7 vezes a receita em risco de uma lista sem critério.
- Random Forest, Gradient Boosting e MLP empataram na AUC; a Regressão Logística venceu pela receita capturada no top 20% e por ser a mais simples de explicar.

Detalhes: [`docs/experimentos.md`](docs/experimentos.md) (todos os modelos testados) e [`docs/model_card.md`](docs/model_card.md) (uso pretendido, limitações e fairness por gênero e idade).

## Dataset
IBM Telco Customer Churn, versão estendida: 7.043 clientes e 33 variáveis (Califórnia, EUA).
Arquivo em `data/raw/Telco_customer_churn.xlsx`; dicionário de dados em `data/raw/data_description.txt`.

## Como executar
Pré-requisito: [uv](https://docs.astral.sh/uv/) instalado (ele instala o Python 3.12 se necessário).

```bash
git clone https://github.com/lsapage/projeto1-telco-churn.git
cd projeto1-telco-churn
uv sync --all-groups      # dependências do projeto, de desenvolvimento e dos notebooks
```

| Comando | O que faz |
|---|---|
| `uv run task train` | treina o campeão e salva `models/churn_model.joblib` (pipeline + limiar de decisão) |
| `uv run task test` | roda os testes (pytest) |
| `uv run task test-cov` | testes com relatório de cobertura |
| `uv run task lint` | verifica o código com o ruff |
| `uv run task format` | formata o código com o ruff |
| `uv run task check` | lint + formatação + testes, sem alterar arquivos (usar antes de cada commit) |
| `uv run task api` | sobe a API em `http://127.0.0.1:8000` (documentação interativa em `/docs`) |

O modelo treinado já está versionado em `models/`, então os testes e a API não dependem de treinar antes.
Os notebooks usam o mesmo ambiente: no VS Code, selecione o interpretador `.venv` do projeto como kernel.

### Usar o modelo em Python
```python
from telco_churn.data import load_raw
from telco_churn.predict import load_model, predict_churn

artefato = load_model()  # carregado uma vez
cliente = load_raw().iloc[0].to_dict()  # um cliente com as colunas do dataset
predict_churn(cliente, artefato)
# {'probabilidade_churn': 0.337..., 'lista_retencao': False}
```
`lista_retencao` é `True` quando a probabilidade é maior ou igual ao limiar de 0,551, que separa os 20% de maior risco nos dados de treino.

### API
Serviço FastAPI que carrega o modelo uma vez, na subida, e avalia um cliente por requisição.

```bash
uv run task api      # http://127.0.0.1:8000 · documentação interativa (Swagger) em /docs
```

| Rota | O que faz |
|---|---|
| `GET /health` | indica se o serviço está no ar e se o modelo foi carregado: `{"status": "ok", "modelo_carregado": true}` |
| `POST /predict` | recebe um cliente e devolve a probabilidade de churn e se ele entra na lista de retenção |

Exemplo, com a API rodando, em outro terminal (o mesmo cliente do exemplo em Python), em bash (Linux, macOS ou Git Bash):
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Tenure Months": 2, "Monthly Charges": 53.85, "Total Charges": 108.15,
       "Senior Citizen": "No", "Partner": "No", "Dependents": "No",
       "Phone Service": "Yes", "Multiple Lines": "No", "Internet Service": "DSL",
       "Online Security": "Yes", "Online Backup": "Yes", "Device Protection": "No",
       "Tech Support": "No", "Streaming TV": "No", "Streaming Movies": "No",
       "Contract": "Month-to-month", "Paperless Billing": "Yes", "Payment Method": "Mailed check"}'
# {"probabilidade_churn":0.337...,"lista_retencao":false}
```

No PowerShell (Windows), onde `curl` é um apelido de outro comando, o equivalente é o `Invoke-RestMethod`:
```powershell
$cliente = @'
{"Tenure Months": 2, "Monthly Charges": 53.85, "Total Charges": 108.15,
 "Senior Citizen": "No", "Partner": "No", "Dependents": "No",
 "Phone Service": "Yes", "Multiple Lines": "No", "Internet Service": "DSL",
 "Online Security": "Yes", "Online Backup": "Yes", "Device Protection": "No",
 "Tech Support": "No", "Streaming TV": "No", "Streaming Movies": "No",
 "Contract": "Month-to-month", "Paperless Billing": "Yes", "Payment Method": "Mailed check"}
'@

Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $cliente
# probabilidade_churn: 0,337...  lista_retencao: False
```

O mesmo teste pode ser feito pelo navegador, em `/docs` → `POST /predict` → *Try it out*, que já traz esse cliente preenchido.

- **Entrada:** as 18 colunas do dataset usadas pelo modelo, com os mesmos nomes. Campo ausente, tipo errado ou valor fora do domínio (por exemplo, `"Contract": "Weekly"`) recebe **422**, com a lista de erros, antes de chegar ao modelo.
- **Sem modelo carregado:** o serviço continua no ar; `/health` responde `"modelo_carregado": false` e `/predict` responde **503**.
- **Log:** cada requisição registra método, rota, status e tempo de resposta; a resposta traz o cabeçalho `X-Process-Time-Ms`.

## Estrutura
```
data/raw/        dados brutos (versionados)
notebooks/       01_eda · 02_baseline · 03_modelagem · 04_tuning
src/telco_churn/ código produtivo
models/          modelo final serializado (pipeline + limiar)
tests/           testes automatizados (pytest)
.github/         integração contínua (GitHub Actions)
docs/            ML Canvas, registro de experimentos, Model Card
```

| Módulo (`src/telco_churn/`) | Responsabilidade |
|---|---|
| `config.py` | caminhos, seed, capacidade do negócio (20%) e listas de colunas |
| `data.py` | carga e limpeza com regras de negócio fixas |
| `features.py` | pré-processamento (imputação, one-hot, padronização) |
| `evaluate.py` | métricas da lista de retenção (recall, precision e receita no top 20%) |
| `train.py` | treino do campeão e cálculo do limiar |
| `predict.py` | carga do modelo e previsão para um cliente |
| `api/schemas.py` | contrato da API: campos e valores aceitos na entrada, formato da saída (Pydantic) |
| `api/main.py` | aplicação FastAPI: carga do modelo na subida, log das requisições, `/health` e `/predict` |

## Convenções
- **Reprodutibilidade:** seed fixa (`SEED = 42`) em separação, folds e modelos; versões travadas no `uv.lock`.
- **Idioma do código:** funções e módulos em inglês; variáveis, chaves de saída e comentários de regra de negócio em português.
- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/) em português, um assunto por commit.

## Status
- [x] ML Canvas e métricas
- [x] EDA e baseline (Regressão Logística)
- [x] Modelagem (Random Forest, MLP, Gradient Boosting), tuning e avaliação no teste
- [x] Refatoração para `src/`, testes (cobertura de 100%) e ruff
- [x] Model Card
- [x] Integração contínua (GitHub Actions): `uv run task check` a cada push e pull request na `main`
- [x] API (FastAPI) com `/health`, `/predict` e testes
- [x] Vídeo de apresentação (método STAR)
