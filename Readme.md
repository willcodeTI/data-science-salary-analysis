# Análise de salários em Data Science

Análise exploratória de salários em Data Science. O dataset cobre 2020–2025; o recorte temporal comparado no gráfico é mais restrito: Data Scientists juniores com remuneração em USD e pelo menos 30 registros no ano, atualmente 2023–2025.

## Objetivos

- Comparar a distribuição anual de salários no recorte selecionado.
- Descrever os dados com média, mediana e desvio padrão.
- Avaliar um modelo de regressão por registro, com One-Hot Encoding e métricas em dados reservados para teste.

## Estrutura

```text
salariosdados/
├── data/dados-imersao-final.csv
├── outputs/evolucao_salarial_usd.png
├── dados.py
├── modelo.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

O arquivo do dataset não é versionado. Baixe o [`dados-imersao-final.csv`](https://www.kaggle.com/datasets/alanogoncalves/salarios-profissionais-dados) no Kaggle e coloque-o na pasta `data/` antes de executar os scripts.

## Análise e decisões sobre os dados

O arquivo contém 133.339 linhas. Foram encontradas 68.722 linhas exatamente repetidas (51,5% do total). Elas são mantidas: não há identificador de pessoa que permita concluir se são duplicações acidentais ou observações distintas com os mesmos valores. Isso significa que as estatísticas e o modelo refletem a frequência das linhas no arquivo, não necessariamente pessoas únicas. No modelo, linhas idênticas são agrupadas na divisão treino/teste para evitar que uma cópia idêntica apareça nos dois conjuntos.

Há 2 registros sem `residencia_iso3` no dataset; o modelo os exclui porque país é uma variável de entrada. Considerando todos os anos, o recorte de Data Scientists juniores em USD tem 655 registros, todos com país conhecido; 626 (95,6%) indicam residência nos EUA. No gráfico de 2023–2025 são 631 registros, dos quais 604 (95,7%) são dos EUA. Portanto, os resultados desse recorte descrevem principalmente o mercado americano e não devem ser generalizados para todos os países nem usados como referência salarial brasileira.

O gráfico e o resumo estatístico usam anos com pelo menos 30 registros. Resultados calculados a partir de `usd`:

| Ano | Registros | Média (USD) | Mediana (USD) | Desvio padrão (USD) |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 53 | 104.293,87 | 110.000 | 38.992,90 |
| 2024 | 377 | 115.190,46 | 108.000 | 47.603,13 |
| 2025 | 201 | 112.196,85 | 100.000 | 46.661,00 |

A mediana abaixo da média em 2024 e 2025 sugere influência de salários altos na média. O desvio padrão também é amplo; consulte as duas medidas em conjunto. A grande quantidade de linhas repetidas pode afetar essa distribuição.

## Modelo

`modelo.py` prevê o valor `usd` por registro usando ano, senioridade, cargo, país, tamanho da empresa e modalidade de trabalho remoto. O pré-processamento e o `RandomForestRegressor` ficam em um pipeline. Uma divisão holdout de 80/20 mantém linhas exatamente iguais no mesmo grupo; MAE e R² são calculados apenas no conjunto de teste. O MAE da mediana do treino é impresso como referência.

O script compara o alvo `usd` com `log1p(usd)` e calcula as métricas após reverter o log para dólares. Ele também agrega `feature_importances_` do modelo logarítmico por variável original. Na execução de referência deste dataset, o modelo em dólares obteve MAE de aproximadamente US$ 47.540 e R² de 0,265; o modelo logarítmico reduziu o MAE para aproximadamente US$ 46.690, mas seu R² caiu para 0,248. Assim, o log melhora o erro absoluto médio neste holdout, mas não melhora a capacidade de explicar a variância.

No modelo logarítmico, as importâncias agregadas foram: país (`residencia_iso3`) 35,8%, cargo 32,3%, senioridade 27,8%, ano 2,1%, trabalho remoto 1,7% e tamanho da empresa 0,4%. Essas importâncias são relativas ao modelo treinado e não implicam causalidade. Os valores dependem da versão das bibliotecas e da composição dos dados. A divisão aleatória avalia registros de anos misturados, não uma previsão de salários de anos futuros; o script não deve ser interpretado como ferramenta de previsão temporal ou recomendação salarial individual.

## Conclusões

- No recorte de juniores em USD, a média sobe de 2023 para 2024 e recua ligeiramente em 2025; a mediana cai entre 2023 e 2025.
- O recorte é fortemente concentrado nos EUA e tem alta dispersão salarial, então média e tendência não representam o mercado brasileiro.
- O modelo melhora o MAE frente à referência simples neste holdout, mas ainda erra em média dezenas de milhares de dólares. O resultado é exploratório e limitado pelas linhas repetidas e pela concentração geográfica.
- Para uma busca de estágio no Brasil, uma análise específica por país e moeda seria mais apropriada.

## Visualização

`dados.py` gera `outputs/evolucao_salarial_usd.png`, um boxplot da distribuição anual, não um gráfico da média.

![Boxplot da distribuição salarial](outputs/evolucao_salarial_usd.png)

## Como executar

```bash
git clone https://github.com/willcodeTI/data-science-salary-analysis.git
cd data-science-salary-analysis
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python dados.py
python modelo.py
```

## Tecnologias e licença

Python 3.10+, pandas, Matplotlib, Seaborn e scikit-learn. Projeto sob licença MIT; consulte `LICENSE`.
