import pandas as pd
import matplotlib.pyplot as plt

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

media_por_ano = (
    dados_filtrados
    .groupby("ano")["salario"]
    .mean()
    .sort_index()
)

print("\n=== Média salarial – Data Scientist Junior (USD) por ano ===")
print(media_por_ano)

#─────────────────────────────────────────────
#Encoding (para uso em modelos de ML)
#─────────────────────────────────────────────
ordem_encoded = pd.get_dummies(ordem, columns=['cargo', 'moeda', 'senioridade'])

#─────────────────────────────────────────────
#visualizações
#─────────────────────────────────────────────


#salario médio por senioridade
plt.figure(figsize=(8, 5))
df.groupby("senioridade")["salario"].mean().plot(kind="bar", color="steelblue", edgecolor="black")
plt.title("Salário Médio por Senioridade", fontsize=14)
plt.xlabel("Senioridade")
plt.ylabel("Salário Médio (USD)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/salario_por_senioridade.png", dpi=150)
plt.show()


#salario médio por moeda
dados_usd = ordem[ordem["moeda"] == "USD"]

plt.figure(figsize=(10, 5))
dados_usd.groupby("ano")["salario"].mean().plot(kind="line", marker="o", color="darkorange")
plt.title("Salário Médio de Data Scientists Juniores em USD ao Longo dos Anos", fontsize=13)
plt.xlabel("Ano")
plt.ylabel("Salário Médio (USD)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("outputs/evolucao_salarial_usd.png", dpi=150)
plt.show()
