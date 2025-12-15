# ACTIVIDAD 3: APRENDIZAJE SUPERVISADO
## Predicción de Precios de Casas

---

## 📋 DESCRIPCIÓN

Esta actividad implementa un modelo de **Aprendizaje Supervisado** usando **Regresión Lineal** para predecir precios de casas basándose en características como tamaño, número de habitaciones y edad.

---

## 📦 ARCHIVOS INCLUIDOS

1. **actividad3_supervisado.py** - Script principal
2. **metricas_actividad3.csv** - Métricas de evaluación
3. **dataset_actividad3_con_predicciones.csv** - Dataset con predicciones
4. **coeficientes_modelo_actividad3.csv** - Coeficientes del modelo

---

## 🚀 CÓMO EJECUTAR

```bash
python actividad3_supervisado.py
```

El script generará automáticamente los 3 archivos CSV con los resultados.

---

## 📊 RESULTADOS OBTENIDOS

### Modelo Utilizado
- **Algoritmo:** Regresión Lineal
- **Tipo:** Aprendizaje Supervisado - Predicción

### Dataset
- **Total de datos:** 200 casas
- **Entrenamiento:** 160 casas (80%)
- **Prueba:** 40 casas (20%)

### Variables
- **Características (X):**
  - tamaño_m2 (50-300 m²)
  - habitaciones (1-5)
  - edad_anos (0-50 años)
- **Objetivo (y):**
  - precio (en dólares)

### Métricas de Evaluación

**En conjunto de PRUEBA:**
- **R² Score:** 0.9782 (97.82% de precisión)
- **Error Cuadrático Medio (MSE):** 271,719,801.54
- **Error Absoluto Medio (MAE):** $13,363.38

### Coeficientes del Modelo

| Variable | Coeficiente | Interpretación |
|----------|-------------|----------------|
| tamaño_m2 | 1,475.22 | Por cada m² adicional, el precio aumenta $1,475.22 |
| habitaciones | 20,490.46 | Por cada habitación adicional, el precio aumenta $20,490.46 |
| edad_anos | -633.79 | Por cada año de antigüedad, el precio disminuye $633.79 |
| Intercepto | 5,480.50 | Precio base |

---

## 📝 PROCESO IMPLEMENTADO

1. ✅ **Obtener datos** - Dataset de 200 casas generado
2. ✅ **Preprocesamiento** - Verificación de datos nulos, separación X/y
3. ✅ **Split** - División 80/20 train/test
4. ✅ **Revisar modelo** - Regresión Lineal seleccionada
5. ✅ **Entrenar modelo** - Entrenamiento con datos de train
6. ✅ **Métricas** - Evaluación con R², MSE, MAE
7. ✅ **Conclusión** - Interpretación de resultados

---

## 💡 CONCLUSIÓN

El modelo de Regresión Lineal predice precios de casas con **alta precisión (97.82%)**. 

**Hallazgos principales:**
- El tamaño es el factor más importante para el precio
- Cada habitación adicional agrega valor significativo
- La antigüedad reduce el precio de manera moderada

**Aplicación práctica:**
Este modelo puede usarse para:
- Estimar precios de mercado
- Valoración de propiedades
- Análisis de inversión inmobiliaria

---

## 🔧 REQUISITOS

```bash
pip install pandas numpy scikit-learn matplotlib
```

---

## 📄 ARCHIVOS CSV GENERADOS

### metricas_actividad3.csv
Contiene las métricas de evaluación del modelo en entrenamiento y prueba.

### dataset_actividad3_con_predicciones.csv
Dataset completo con columnas adicionales:
- `precio_predicho` - Predicción del modelo
- `error_absoluto` - Diferencia entre precio real y predicho

### coeficientes_modelo_actividad3.csv
Coeficientes del modelo entrenado para cada variable.

---

**Actividad completada exitosamente** ✅
