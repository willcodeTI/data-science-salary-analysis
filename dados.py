from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DATA_PATH = Path("data/dados-imersao-final.csv")
OUTPUT_PATH = Path("outputs/evolucao_salarial_usd.png")


def analisar() -> None:
    df = pd.read_csv(DATA_PATH, sep=";")
    duplicatas = int(df.duplicated().sum())
    sem_pais = int(df["residencia_iso3"].isna().sum())
    print(f"Registros originais: {len(df):,}")
    print(f"Linhas exatamente repetidas: {duplicatas:,} (mantidas na análise)")
    print(f"Registros sem país no dataset: {sem_pais:,}")

    filtro = (
        (df["cargo"] == "Data Scientist")
        & (df["senioridade"] == "junior")
        & (df["moeda"] == "USD")
    )
    dados_todos_anos = df.loc[filtro].copy()
    paises_todos_anos = dados_todos_anos["residencia_iso3"].value_counts()
    total_todos_anos = int(paises_todos_anos.sum())
    eua_todos_anos = int(paises_todos_anos.get("USA", 0))
    percentual_eua_todos_anos = (
        eua_todos_anos / total_todos_anos * 100 if total_todos_anos else 0
    )
    print(
        f"Data Scientists juniores em USD, todos os anos: "
        f"{len(dados_todos_anos)} registros; entre os "
        f"{total_todos_anos} com país conhecido, {eua_todos_anos} nos EUA "
        f"({percentual_eua_todos_anos:.1f}%)"
    )

    dados = dados_todos_anos.dropna(subset=["residencia_iso3"])
    contagem = dados.groupby("ano")["usd"].count()
    anos_analisados = contagem[contagem >= 30].index
    dados = dados[dados["ano"].isin(anos_analisados)]

    resumo = dados.groupby("ano")["usd"].agg(
        registros="count", media="mean", mediana="median", desvio_padrao="std"
    )
    print("\n=== Data Scientist junior, USD, anos com pelo menos 30 registros ===")
    print(resumo.round(2).to_string())

    paises = dados["residencia_iso3"].value_counts()
    total = int(paises.sum())
    eua = int(paises.get("USA", 0))
    percentual_eua = eua / total * 100 if total else 0
    print(
        f"No gráfico (anos com pelo menos 30 registros): "
        f"{eua}/{total} nos EUA ({percentual_eua:.1f}%)"
    )

    for ano, grupo in dados.groupby("ano", sort=True):
        print(f"\n=== Estatísticas de {ano} (USD) ===")
        print(grupo["usd"].describe().round(2).to_string())
        print("10 maiores valores:")
        print(grupo["usd"].nlargest(10).to_string(index=False))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    sns.boxplot(x="ano", y="usd", data=dados, color="darkorange")
    plt.title("Distribuição salarial de Data Scientists juniores por ano")
    plt.xlabel("Ano")
    plt.ylabel("Salário anual (USD)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=150)
    plt.show()


if __name__ == "__main__":
    analisar()