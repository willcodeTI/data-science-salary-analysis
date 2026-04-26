import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
#──────────────────────────────────────────────
#carregamento dos dados
#──────────────────────────────────────────────

df = pd.read_csv("data/dados-imersao-final.csv", sep=';')

df = df.copy()

ordem= df.sort_values(by='ano', ascending=False).reset_index(drop=True) #ordenando por ano (mais recente primeiro)

print("=== Primeiras linhas ===")
print( str(ordem.head()))
print("\n=== Últimas linhas ===")
print(str(ordem.tail()))

#──────────────────────────────────────────────
#período da análise
#──────────────────────────────────────────────

comeco = ordem['ano'].min()
fim = ordem['ano'].max()
print(f"\nPeríodo analisado: {comeco} – {fim}")

#──────────────────────────────────────────────
#informações gerais do dataset
#──────────────────────────────────────────────

print("\n=== Informações do Dataset ===")
ordem.info()

print("\n=== Estatísticas Descritivas ===")
print(ordem.describe())


#──────────────────────────────────────────────
#limpeza dos dados
#──────────────────────────────────────────────

# Os valores nulos em 'residencia_iso3' representam < 1% do total,
# portanto optou-se pela remoção para preservar a integridade dos dados.

ordem = ordem.dropna(subset=['residencia_iso3'])
ordem = ordem.drop_duplicates() #removendo duplicatas, se existirem

print( str(ordem.isnull().sum()))

ordem['residencia_iso3'].value_counts(dropna=False)
print(f"O número total de valores nulos na coluna 'residencia_iso3' é: {ordem['residencia_iso3'].isnull().sum()}")

print(str(ordem.describe()))


#─────────────────────────────────────────────
#Análise dos dados
#─────────────────────────────────────────────

filtro = (
    (ordem['cargo'] == 'Data Scientist') &
    (ordem['senioridade'] == 'junior') &
    (ordem['moeda'] == 'USD')
)

dados_filtrados = ordem[filtro]
contagem = dados_filtrados.groupby('ano')['salario'].count()
anos_confiaveis = contagem[contagem >= 30].index
dados_confiaveis = dados_filtrados[dados_filtrados['ano'].isin(anos_confiaveis)]

media_por_ano = (
    dados_confiaveis
    .groupby("ano")["salario"]
    .mean()
    .sort_index()
)


print("\n=== Média salarial – Data Scientist Junior (USD) por ano ===")
print(media_por_ano)

dados_2023 = dados_confiaveis[dados_confiaveis["ano"] == 2023]['salario']
print("\n=== Estatísticas Descritivas para 2023 (USD) ===")
print(dados_2023.describe())
print(dados_2023.nlargest(10))

dados_2024 = dados_confiaveis[dados_confiaveis["ano"] == 2024]['salario']
print("\n=== Estatísticas Descritivas para 2024 (USD) ===")
print(dados_2024.describe())
print(dados_2024.nlargest(10))

dados_2025 = dados_confiaveis[dados_confiaveis["ano"] == 2025]['salario']
print("\n=== Estatísticas Descritivas para 2025 (USD) ===")
print(dados_2025.describe())
print(dados_2025.nlargest(10))

#─────────────────────────────────────────────
#Encoding (para uso em modelos de ML)
#─────────────────────────────────────────────
ordem_encoded = pd.get_dummies(ordem, columns=['cargo', 'moeda', 'senioridade'])


#─────────────────────────────────────────────
#visualização dos dados
#─────────────────────────────────────────────

#salario médio por moeda
dados_usd = dados_confiaveis[dados_confiaveis["moeda"] == "USD"]

plt.figure(figsize=(10, 5))
sns.boxplot(x="ano", y="salario", data=dados_usd )
plt.title("Salário Médio de Data Scientists Juniores em USD ao Longo dos Anos", fontsize=13)
plt.xlabel("Ano")
plt.ylabel("Salário Médio (USD)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("outputs/evolucao_salarial_usd.png", dpi=150)
plt.show()