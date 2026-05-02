from dados import media_por_ano
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np

x = media_por_ano.index.values.reshape(-1, 1)  # Anos como variável independente
y = media_por_ano.values  # Salário médio como variável dependente

modelo = LinearRegression()
modelo.fit(x, y)
y_pred = modelo.predict(x)


if __name__ == "__main__":

    while True:
            
        prev_ano = int(input("===> Digite o ano para previsão do salário médio: "))
        if prev_ano > 2025:
            previsão_ano = modelo.predict(np.array([[prev_ano]]))
            mae = mean_absolute_error(y, y_pred)
            r2 = r2_score(y, y_pred)
            print(f"Erro Absoluto Médio: {mae}") # Erro médio entre os valores reais e previstos
            print(f"Coeficiente de Determinação (R²): {r2}") # R² indica a proporção da variância dos salários que é explicada pelo modelo (0 a 1, onde 1 é perfeito)
            print(f"Previsão de salário médio para Data Scientists Juniores em {prev_ano} (USD): {previsão_ano[0]:.2f}")
            print("========================================")
            continue
        elif prev_ano == 0:
            print("Encerrando o programa...")
            break
        else:
            print("Entrada inválida. Por favor, digite um número inteiro para o ano.")
