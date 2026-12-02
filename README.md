# Risco de Credito - Previsao de Inadimplencia (Opcao A)

Projeto SCTEC Aperfeicoar - Integracao de IA com Dados T2.

## 1. Contexto e objetivo de negocio
Um banco precisa prever se um cliente sera inadimplente (`loan_status = 1`) ou honrara o emprestimo (`loan_status = 0`).
- **Falso Positivo (FP):** bom pagador classificado como risco. O banco perde os juros daquele cliente.
- **Falso Negativo (FN):** mau pagador aprovado. O banco perde o principal emprestado.

Premissa de custo (ajustavel em `src/train.py`): **FN custa 5x um FP** (`CUSTO_FN=5`, `CUSTO_FP=1`).

## 2. Principais descobertas da EDA
Base: 32.581 linhas x 12 colunas (`reports/describe.csv`, graficos em `reports/eda_*.png`).
- **Desbalanceamento:** 78,2% adimplentes e 21,8% inadimplentes. Accuracy sozinha engana, por isso usamos F1, Recall e ROC-AUC.
- **Nulos:** `person_emp_length` (895) e `loan_int_rate` (3.116).
- **Duplicados:** 165 linhas.
- **Valores impossiveis:** idade ate 144 anos e tempo de emprego ate 123 anos (7 linhas).
- **Renda:** muito assimetrica (maximo de 6.000.000 contra mediana de 55.000).
- **Risco por nota:** a inadimplencia sobe de 10% (grade A) para 98% (grade G).
- **Correlacao:** `loan_int_rate`, `loan_grade` e o comprometimento de renda separam bem as classes.

**Diagnostico:** a base e desbalanceada e tem erros de digitacao pontuais e caudas longas legitimas. A limpeza precisou
separar erro (remover) de cauda legitima (transformar), e os nulos exigem imputacao ajustada so no treino.

### Dicionario de dados
| coluna | descricao |
|---|---|
| person_age | idade |
| person_income | renda anual |
| person_home_ownership | RENT / OWN / MORTGAGE / OTHER |
| person_emp_length | anos de emprego |
| loan_intent | finalidade do emprestimo |
| loan_grade | nota de risco do credito (A a G) |
| loan_amnt | valor do emprestimo |
| loan_int_rate | taxa de juros |
| loan_status | **alvo** (1 = inadimplente) |
| cb_person_default_on_file | historico de calote (Y/N) |
| cb_person_cred_hist_length | tempo de historico de credito (anos) |
| **comprometimento_renda** | **NOVA:** `(loan_amnt / person_income) * 100`, em `src/features.py` |

`loan_percent_income` foi descartada por ser quase a mesma informacao da nova feature (redundancia).

## 3. Limpeza e decisoes (sem Data Leakage)
- **Duplicados:** 165 removidos (repeticao de registro nao agrega informacao e infla o treino/teste).
- **Nulos:** imputacao por **mediana** (numericas, pois a distribuicao e assimetrica) e **moda** (categoricas), via `SimpleImputer`
  dentro do `Pipeline`, ajustado (`fit`) apenas no treino.
- **Outliers:** idade > 100 e emprego > 60 anos sao erros de digitacao, entao as 7 linhas foram **removidas**.
  Renda e valor do emprestimo sao caudas legitimas: **mantidas** e tratadas com `log1p` + `StandardScaler`
  (necessario para a Regressao Logistica; arvores sao robustas a escala e outliers).
- **Feature:** divisao protegida (renda <= 0 vira NaN, nunca divide por zero). A mesma funcao roda no treino e na API.
- **Split:** `train_test_split(test_size=0.20, stratify=y)` **antes** de qualquer imputacao, escala ou encoding.
- **Encoding:** `OneHotEncoder(handle_unknown="ignore")` em `ColumnTransformer` dentro do `Pipeline`.
- **Desbalanceamento:** `class_weight="balanced"` nos estimadores, so no treino.

## 4. Modelos e overfitting
Duas familias, 4 valores de hiperparametro cada (tabela completa em `reports/tabela_overfitting.csv`, grafico em `reports/overfitting.png`):

| Modelo | Hiperparametro | AUC treino | AUC teste | F1 teste | Recall teste |
|---|---|---|---|---|---|
| Regressao Logistica | C=0,001 | 0,854 | 0,856 | 0,607 | 0,795 |
| Regressao Logistica | C=0,01 | 0,866 | 0,866 | 0,624 | 0,798 |
| Regressao Logistica | C=0,1 | 0,871 | 0,871 | 0,627 | 0,796 |
| Regressao Logistica | C=10 | 0,875 | 0,875 | 0,635 | 0,797 |
| Random Forest | max_depth=2 | 0,871 | 0,874 | 0,656 | 0,748 |
| Random Forest | max_depth=5 | 0,904 | 0,904 | 0,741 | 0,782 |
| Random Forest | max_depth=10 | 0,949 | 0,929 | 0,789 | 0,770 |
| Random Forest | max_depth=25 | **1,000** | 0,936 | 0,821 | 0,761 |

**Overfitting:** a Regressao Logistica tem treino igual a teste (gap ~0), mas satura em AUC ~0,87 (subajuste: e linear).
Na Random Forest, a partir de `max_depth=10` o AUC de treino passa o de teste. Com `max_depth=25` o modelo decora o treino
(AUC 1,000 e F1 0,9996 no treino, contra 0,821 de F1 no teste, e o Recall cai de 1,00 para 0,76).
O ponto de equilibrio e `max_depth=10`: AUC de teste 0,929 com gap de apenas 0,019. A regra de selecao foi o maior AUC em
validacao cruzada de 5 folds **no treino**, entre configuracoes com gap treino-teste < 0,03. O conjunto de teste nao escolhe o modelo.

## 5. Matriz de confusao e veredito
Dois melhores modelos (`reports/matrizes_confusao.png`), threshold escolhido por probabilidades out-of-fold do treino:

| Modelo | Threshold | FP | FN | Custo (FP=1, FN=5) | AUC teste |
|---|---|---|---|---|---|
| Regressao Logistica (C=10) | 0,47 | 1.115 | 268 | 2.455 | 0,875 |
| **Random Forest (max_depth=10)** | **0,42** | **511** | **276** | **1.891** | **0,929** |

**Veredito: Random Forest (max_depth=10), threshold 0,42.** Com o mesmo nivel de FN (276 contra 268), erra 604 bons pagadores a menos
(511 contra 1.115), o que reduz o custo em cerca de 23%. Como um FN custa mais que um FP, o threshold fica abaixo de 0,5, favorecendo o Recall
da classe inadimplente (0,81). Ressalva: o custo 5:1 e uma premissa. Com o threshold 0,5 o custo no teste ficou parecido (1.888), entao o ganho
do threshold e pequeno e a vantagem vem principalmente do modelo.
O modelo e o threshold ficam serializados em `models/credit_model.joblib`.

## 6. Como rodar
```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
# coloque a base em data/opcao_A.csv
python -m src.train               # EDA, treino, avaliacao e gera models/credit_model.joblib
uvicorn app.main:app --reload     # API em http://127.0.0.1:8000/docs
```
Exemplo de chamada:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
 "person_age":25,"person_income":30000,"person_home_ownership":"RENT","person_emp_length":null,
 "loan_intent":"PERSONAL","loan_grade":"D","loan_amnt":20000,"loan_int_rate":16.5,
 "cb_person_default_on_file":"Y","cb_person_cred_hist_length":3}'
```
Resposta: probabilidade de inadimplencia, threshold, classificacao de risco (`ALTO`/`BAIXO`) e acao recomendada.
`GET /health` retorna o status e o modelo carregado.

## Estrutura
```
src/features.py   feature comprometimento_renda
src/data_prep.py  limpeza e Pipeline/ColumnTransformer
src/train.py      EDA, modelagem, threshold, serializacao
app/schemas.py    contrato Pydantic
app/main.py       FastAPI (/health, /predict)
models/           pipeline campeao (.joblib)
reports/          graficos e tabelas
```
