from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path("data/dados-imersao-final.csv")
CATEGORICAL_FEATURES = [
    "senioridade",
    "cargo",
    "residencia_iso3",
    "tamanho_empresa",
    "remoto",
]
NUMERIC_FEATURES = ["ano"]
TARGET = "usd"


def criar_modelo() -> Pipeline:
    pre_processamento = ColumnTransformer(
        [
            (
                "categoricas",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("ano", "passthrough", NUMERIC_FEATURES),
        ]
    )
    return make_pipeline(
        pre_processamento,
        RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=42,
        ),
    )


def imprimir_importancias(modelo: Pipeline) -> None:
    pre_processamento = cast(ColumnTransformer, modelo[0])
    nomes_features = pre_processamento.get_feature_names_out()
    regressor = cast(RandomForestRegressor, modelo[-1])
    importancias = regressor.feature_importances_
    importancias_por_variavel = {
        feature: 0.0 for feature in CATEGORICAL_FEATURES + NUMERIC_FEATURES
    }

    for nome_feature, importancia in zip(nomes_features, importancias):
        for feature in CATEGORICAL_FEATURES:
            if nome_feature.startswith(f"categoricas__{feature}_"):
                importancias_por_variavel[feature] += importancia
                break
        else:
            importancias_por_variavel["ano"] += importancia

    print("\nImportância das variáveis no modelo log(USD):")
    for feature, importancia in sorted(
        importancias_por_variavel.items(), key=lambda item: item[1], reverse=True
    ):
        print(f"{feature}: {importancia:.1%}")


def avaliar_modelo() -> None:
    dados = pd.read_csv(DATA_PATH, sep=";")
    duplicatas = int(dados.duplicated().sum())
    print(f"Registros originais: {len(dados):,}")
    print(f"Linhas exatamente repetidas: {duplicatas:,} (mantidas)")

    colunas = CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET]
    dados = dados.dropna(subset=colunas)
    X = dados[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = dados[TARGET]

    grupos = pd.util.hash_pandas_object(dados, index=False)
    divisao = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    indices_treino, indices_teste = next(divisao.split(X, y, groups=grupos))
    X_treino, X_teste = X.iloc[indices_treino], X.iloc[indices_teste]
    y_treino, y_teste = y.iloc[indices_treino], y.iloc[indices_teste]

    mae_base = mean_absolute_error(y_teste, [y_treino.median()] * len(y_teste))

    print(f"\nTreino: {len(X_treino):,} registros | Teste: {len(X_teste):,} registros")
    print("Métricas calculadas somente no conjunto de teste:")
    print(f"MAE da referência (mediana do treino): US$ {mae_base:,.2f}")

    modelo_log = None
    for nome_alvo, transformar, reverter in (
        ("USD", lambda valores: valores, lambda valores: valores),
        ("log(USD)", np.log1p, np.expm1),
    ):
        modelo = criar_modelo()
        modelo.fit(X_treino, transformar(y_treino))
        previsoes = reverter(modelo.predict(X_teste))
        mae = mean_absolute_error(y_teste, previsoes)
        r2 = r2_score(y_teste, previsoes)
        print(f"{nome_alvo} -> MAE: US$ {mae:,.2f} | R²: {r2:.3f}")
        if nome_alvo == "log(USD)":
            modelo_log = modelo

    if modelo_log is not None:
        imprimir_importancias(modelo_log)

    print("\nEsta avaliação estima salários em registros semelhantes; não é previsão futura.")


if __name__ == "__main__":
    avaliar_modelo()
