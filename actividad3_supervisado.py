"""
ACTIVIDAD 3: APRENDIZAJE SUPERVISADO - PREDICCIÓN DE PRECIOS
Modelo de Regresión para predecir precios de casas
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt

print("=" * 60)
print("ACTIVIDAD 3: APRENDIZAJE SUPERVISADO - PREDICCIÓN")
print("=" * 60)

# 1. OBTENER DATOS
print("\n1. CARGANDO DATOS...")
# Creamos un dataset simple de precios de casas
np.random.seed(42)
n_samples = 200

# Variables: tamaño (m2), habitaciones, edad de la casa
tamano = np.random.uniform(50, 300, n_samples)
habitaciones = np.random.randint(1, 6, n_samples)
edad = np.random.uniform(0, 50, n_samples)

# Precio basado en una fórmula con algo de ruido
precio = (tamano * 1500) + (habitaciones * 20000) - (edad * 500) + np.random.normal(0, 20000, n_samples)

# Crear DataFrame
datos = pd.DataFrame({
    'tamano_m2': tamano,
    'habitaciones': habitaciones,
    'edad_anos': edad,
    'precio': precio
})

print(f"Total de datos: {len(datos)}")
print("\nPrimeras filas del dataset:")
print(datos.head())
print("\nEstadísticas descriptivas:")
print(datos.describe())

# 2. PREPROCESAMIENTO
print("\n2. PREPROCESAMIENTO DE DATOS...")
# Verificar valores nulos
print(f"Valores nulos: {datos.isnull().sum().sum()}")

# Separar características (X) y variable objetivo (y)
X = datos[['tamano_m2', 'habitaciones', 'edad_anos']]
y = datos['precio']

print(f"Características (X): {X.shape}")
print(f"Variable objetivo (y): {y.shape}")

# 3. SPLIT (DIVIDIR DATOS)
print("\n3. DIVIDIENDO DATOS EN ENTRENAMIENTO Y PRUEBA...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Datos de entrenamiento: {len(X_train)}")
print(f"Datos de prueba: {len(X_test)}")

# 4. REVISAR EL MODELO
print("\n4. MODELO SELECCIONADO...")
print("Modelo: Regresión Lineal")
print("Tipo: Aprendizaje Supervisado - Predicción")

# 5. ENTRENAR EL MODELO
print("\n5. ENTRENANDO EL MODELO...")
modelo = LinearRegression()
modelo.fit(X_train, y_train)
print("Modelo entrenado exitosamente!")

# Mostrar coeficientes
print("\nCoeficientes del modelo:")
for i, col in enumerate(X.columns):
    print(f"  {col}: {modelo.coef_[i]:.2f}")
print(f"  Intercepto: {modelo.intercept_:.2f}")

# 6. MÉTRICAS
print("\n6. EVALUANDO EL MODELO (MÉTRICAS)...")

# Predicciones
y_pred_train = modelo.predict(X_train)
y_pred_test = modelo.predict(X_test)

# Métricas en entrenamiento
print("\nMétricas en ENTRENAMIENTO:")
print(f"  R² Score: {r2_score(y_train, y_pred_train):.4f}")
print(f"  Error Cuadrático Medio (MSE): {mean_squared_error(y_train, y_pred_train):.2f}")
print(f"  Error Absoluto Medio (MAE): {mean_absolute_error(y_train, y_pred_train):.2f}")

# Métricas en prueba
print("\nMétricas en PRUEBA:")
r2 = r2_score(y_test, y_pred_test)
mse = mean_squared_error(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)
print(f"  R² Score: {r2:.4f}")
print(f"  Error Cuadrático Medio (MSE): {mse:.2f}")
print(f"  Error Absoluto Medio (MAE): {mae:.2f}")

# Ejemplo de predicción
print("\n--- EJEMPLO DE PREDICCIÓN ---")
ejemplo = [[120, 3, 10]]  # 120m2, 3 habitaciones, 10 años
precio_predicho = modelo.predict(ejemplo)[0]
print(f"Casa de 120m², 3 habitaciones, 10 años de edad")
print(f"Precio predicho: ${precio_predicho:,.2f}")

# 7. CONCLUSIÓN
print("\n" + "=" * 60)
print("7. CONCLUSIÓN")
print("=" * 60)
print(f"""
El modelo de Regresión Lineal fue entrenado con {len(X_train)} datos
y evaluado con {len(X_test)} datos de prueba.

RESULTADOS:
- R² Score: {r2:.4f} (explica el {r2*100:.2f}% de la variabilidad)
- Error Absoluto Medio: ${mae:,.2f}

INTERPRETACIÓN:
El modelo predice precios de casas basándose en el tamaño, número de 
habitaciones y edad. Un R² de {r2:.4f} indica un {'buen' if r2 > 0.7 else 'moderado'} ajuste.

Las variables más influyentes son:
1. Tamaño (m²): A mayor tamaño, mayor precio
2. Habitaciones: Cada habitación adicional aumenta el precio
3. Edad: A mayor edad, menor precio

El modelo es útil para estimar precios de casas con características similares.
""")
print("=" * 60)

# Guardar resultados en CSV
resultados_metricas = pd.DataFrame({
    'Métrica': ['R² Score', 'MSE', 'MAE'],
    'Entrenamiento': [r2_score(y_train, y_pred_train), 
                      mean_squared_error(y_train, y_pred_train),
                      mean_absolute_error(y_train, y_pred_train)],
    'Prueba': [r2, mse, mae]
})

# Guardar dataset original con predicciones
datos['precio_predicho'] = modelo.predict(X)
datos['error_absoluto'] = abs(datos['precio'] - datos['precio_predicho'])

# Exportar archivos
resultados_metricas.to_csv('metricas_actividad3.csv', index=False)
datos.to_csv('dataset_actividad3_con_predicciones.csv', index=False)

# Guardar coeficientes del modelo
coeficientes = pd.DataFrame({
    'Variable': list(X.columns) + ['Intercepto'],
    'Coeficiente': list(modelo.coef_) + [modelo.intercept_]
})
coeficientes.to_csv('coeficientes_modelo_actividad3.csv', index=False)

print("\n✅ Archivos CSV generados:")
print("   - metricas_actividad3.csv")
print("   - dataset_actividad3_con_predicciones.csv")
print("   - coeficientes_modelo_actividad3.csv")
