-- Data Science Salary Analysis
Análise exploratória de salários na área de Data Science, com foco em profissionais juniores remunerados em USD, cobrindo o período de 2020 a 2025.

-- Objetivos

Compreender a distribuição salarial por cargo e nível de senioridade
Analisar a evolução dos salários de Data Scientists juniores ao longo dos anos
Preparar os dados para uso em modelos de Machine Learning via One-Hot Encoding

-- Estrutura do Projeto
SALARIOSDADOS/
│
├── data/
│   └── dados-imersao-final.csv   # Dataset original (não versionado)
│   
├── outputs/
│   ├── salario_por_senioridade.png
│   └── evolucao_salarial_usd.png
│
├── dados.py                   # Script principal de análise
├── modelo.py                    # Aplicação do machine learning
├── requirements.txt              # Dependências do projeto
├── .gitignore
└── README.md

-- Visualizações Geradas
Gráfico Descrição salario_por_senioridade.png Salário médio agrupado por nível de senioridade evolucao_salarial_usd.png Evolução anual do salário médio em USD

-- Decisões de Limpeza

A coluna residencia_iso3 apresentou valores nulos em menos de 1% dos registros
Optou-se pela remoção dessas linhas para preservar a integridade da análise
As variáveis categóricas (cargo, moeda, senioridade) foram convertidas via One-Hot Encoding para uso em modelos preditivos


-- Como Executar

1. Clone o repositório
bashgit clone https://github.com/willcodeTI/data-science-salary-analysis.git
cd data-science-salary-analysis

2. Crie e ative um ambiente virtual
bashpython -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

3. Instale as dependências
bashpip install -r requirements.txt

4. Adicione o dataset
Coloque o arquivo dados-imersao-final.csv dentro da pasta data/.

5. Execute a análise
bashpython dados.py
Os gráficos serão salvos automaticamente na pasta outputs/.

-- Tecnologias Utilizadas

Python 3.10+
Pandas — manipulação e análise de dados
Matplotlib — visualização de dados


-- Licença
Este projeto está licenciado sob a MIT License.
