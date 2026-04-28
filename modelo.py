from dados import media_por_ano
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np

x = media_por_ano.index.values.reshape(-1, 1)  # Anos como variável independente
y = media_por_ano.values  # Salário médio como variável dependente

modelo = LinearRegression()
modelo.fit(x, y)
y_pred = modelo.predict(x)

prev_ano = int(input("Digite o ano para previsão do salário médio: "))
previsão_ano = modelo.predict(np.array([[prev_ano]]))

mae = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)
print(f"Erro Absoluto Médio: {mae}") # Erro médio entre os valores reais e previstos
print(f"Coeficiente de Determinação (R²): {r2}") # R² indica a proporção da variância dos salários que é explicada pelo modelo (0 a 1, onde 1 é perfeito)

print(f"Previsão de salário médio para Data Scientists Juniores em {prev_ano} (USD): {previsão_ano[0]:.2f}")