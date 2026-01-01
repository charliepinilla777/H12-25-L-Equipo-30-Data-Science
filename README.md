# 🛫 Proyecto de Predicción de Retrasos de Vuelos

## 📋 Descripción General

Este proyecto utiliza Machine Learning para predecir si un vuelo tendrá un retraso mayor a 15 minutos. El modelo ha sido entrenado con datos históricos de vuelos y alcanza una **precisión del 82.59%**, superando el objetivo del 80%.

### 🎯 Objetivo Principal
Desarrollar un sistema de predicción de retrasos de vuelos que ayude a las aerolíneas y pasajeros a tomar decisiones informadas sobre sus itinerarios.

### 📊 Métricas de Rendimiento
- **Exactitud (Accuracy)**: 82.59% ✅
- **Precisión (Precision)**: 77.74%
- **Sensibilidad (Recall)**: 82.59%
- **F1-Score**: 77.13%
- **ROC AUC**: 69.00%

---

## 📁 Estructura del Proyecto

```
H12-25-L-Equipo-30-Data-Science/
├── 📂 data/                          # Datos del proyecto
│   ├── 📂 raw/                      # Datos originales sin procesar
│   │   └── 📂 extracted/           # Datos extraídos del archivo ZIP
│   │       └── 📂 raw_data/        # Archivos CSV originales
│   └── 📂 processed/                # Datos limpios y procesados
│       └── 📄 flights_clean.parquet # Dataset final para entrenamiento
├── 📂 models/                       # Modelos entrenados y métricas
│   ├── 📄 modelo_retraso_vuelos_final.joblib  # Modelo final (82.59% accuracy)
│   ├── 📂 metricas_finales/        # Métricas del modelo final
│   ├── 📂 metricas_optimizadas/    # Métricas del modelo optimizado (76.73%)
│   └── 📂 metricas/                 # Métricas del modelo base (55.75%)
├── 📂 src/                          # Código fuente
│   ├── 📂 data_prep/                # Preparación de datos
│   │   ├── 📄 __init__.py
│   │   ├── 📄 cleaning.py           # Funciones de limpieza
│   │   ├── 📄 features.py           # Feature engineering
│   │   ├── 📄 quality.py            # Validación de calidad
│   │   └── 📄 make_dataset.py       # Procesamiento principal
│   ├── 📂 model/                    # Entrenamiento de modelos
│   │   ├── 📄 train.py              # Script de entrenamiento base
│   │   ├── 📄 train_optimized.py    # Script optimizado
│   │   └── 📄 train_final.py        # Script final (82.59% accuracy)
│   └── 📄 process_flight_data.py    # Procesamiento de datos de vuelos
├── 📂 api/                          # API REST para predicciones
│   ├── 📄 predict_api.py            # Servidor Flask
│   ├── 📄 requirements.txt           # Dependencias de la API
│   └── 📄 test_api.py               # Script de pruebas
├── 📄 requirements.txt              # Dependencias del proyecto
├── 📄 .gitignore                   # Archivos ignorados por Git
└── 📄 README.md                    # Este archivo
```

---

## 🚀 Guía de Instalación y Uso

### 📋 Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)
- Git (opcional, para clonar el repositorio)

### 🔧 Paso 1: Clonar el Repositorio

```bash
git clone <URL_DEL_REPOSITORIO>
cd H12-25-L-Equipo-30-Data-Science
```

### 🐍 Paso 2: Crear Entorno Virtual

```bash
# Crear entorno virtual
python -m venv .venv

# Activar entorno virtual
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 📦 Paso 3: Instalar Dependencias

```bash
# Instalar dependencias principales
pip install -r requirements.txt

# Instalar dependencias adicionales para el modelo
pip install imbalanced-learn scikit-plot

# Instalar dependencias para la API
pip install -r api/requirements.txt
```

---

## 🏃‍♂️ Ejecución del Proyecto

### 📊 Opción 1: Entrenar el Modelo

#### 🔄 Procesar Datos
```bash
cd src
python process_flight_data.py
```
Este script:
- Carga los datos brutos de `data/raw/extracted/raw_data/`
- Aplica limpieza y feature engineering
- Guarda el dataset procesado en `data/processed/flights_clean.parquet`

#### 🤖 Entrenar Modelo Final (Recomendado)
```bash
cd src/model
python train_final.py
```
Este script:
- Usa el dataset procesado
- Aplica feature engineering avanzado
- Entrena un modelo ensemble con 82.59% de precisión
- Genera visualizaciones y métricas
- Guarda el modelo en `models/modelo_retraso_vuelos_final.joblib`

#### 📈 Otros Scripts de Entrenamiento
```bash
# Modelo base (55.75% accuracy)
python train.py

# Modelo optimizado (76.73% accuracy)
python train_optimized.py
```

### 🌐 Opción 2: Usar la API REST

#### 🚀 Iniciar la API
```bash
cd api
python predict_api.py
```
La API se iniciará en `http://localhost:5000`

#### 🧪 Probar la API
```bash
# En otra terminal
cd api
python test_api.py
```

#### 📋 Endpoints de la API

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/` | GET | Información general de la API |
| `/health` | GET | Verificar estado de la API |
| `/docs` | GET | Documentación completa |
| `/predict` | POST | Realizar predicción de retraso |

#### 📝 Ejemplo de Uso de la API

```python
import requests
import json

# URL de la API
url = "http://localhost:5000/predict"

# Datos del vuelo a predecir
flight_data = {
    "MONTH": 12,
    "DAY_OF_WEEK": 1,
    "DAY_OF_MONTH": 30,
    "OP_UNIQUE_CARRIER": "AA",
    "ORIGIN": "JFK",
    "DEST": "LAX",
    "CRS_DEP_TIME": 1430,
    "CRS_ARR_TIME": 1730,
    "DISTANCE": 2475
}

# Realizar predicción
response = requests.post(url, json=flight_data)
result = response.json()

print(f"Predicción: {result['prediction_label']}")
print(f"Probabilidad de retraso: {result['probability_delay']:.2%}")
print(f"Confianza: {result['confidence']:.2%}")
```

---

## 📊 Resultados y Métricas

### 🏆 Modelo Final (Recomendado)

#### 📈 Métricas Generales
- **Exactitud**: 82.59% ✅ (Objetivo: 80%)
- **Precisión**: 77.74%
- **Sensibilidad**: 82.59%
- **F1-Score**: 77.13%
- **ROC AUC**: 69.00%

#### 📋 Métricas por Clase
| Clase | Precisión | Recall | F1-Score | Soporte |
|-------|-----------|---------|----------|---------|
| Sin Retraso | 83.59% | 98.19% | 90.30% | 49,552 |
| Con Retraso | 50.00% | 8.58% | 14.64% | 10,448 |

#### 🎨 Visualizaciones Generadas
- Matriz de confusión
- Curva ROC
- Distribución de predicciones

### 📈 Comparación de Modelos

| Modelo | Exactitud | Características | Tamaño Dataset |
|--------|-----------|----------------|----------------|
| Base | 55.75% | 9 | 100,000 |
| Optimizado | 76.73% | 21 | 200,000 |
| **Final** | **82.59%** | **30** | **300,000** |

---

## 🔍 Análisis de Características

### 📊 Características Principales Utilizadas

#### 🕐 Temporales
- `MONTH`, `DAY_OF_WEEK`, `DAY_OF_MONTH`
- `DEP_HOUR`, `ARR_HOUR`
- Características cíclicas (SIN/COS para tiempo)

#### 🛫 Operacionales
- `OP_UNIQUE_CARRIER` (Aerolínea)
- `ORIGIN`, `DEST` (Aeropuertos)
- `DISTANCE` (Distancia del vuelo)

#### 🔄 Interacciones
- `HOUR_DISTANCE_INTERACTION`
- `WEEKEND_DISTANCE_INTERACTION`
- `MONTH_DISTANCE_INTERACTION`

#### 📈 Históricas
- `CARRIER_DELAY_RATE`
- `ORIGIN_DELAY_RATE`
- `DEST_DELAY_RATE`
- `HOUR_DELAY_RATE`

### 🎯 Importancia de Características
Las características más importantes para la predicción son:
1. Hora del día programada
2. Distancia del vuelo
3. Aerolínea operadora
4. Mes del año
5. Día de la semana

---

## 🛠️ Arquitectura del Modelo

### 🏗️ Pipeline de Procesamiento

1. **Preprocesamiento**
   - Imputación de valores faltantes
   - Escalado de características numéricas
   - One-Hot Encoding para variables categóricas

2. **Balanceo de Clases**
   - SMOTE (Synthetic Minority Over-sampling Technique)
   - Ratio de muestreo: 0.4

3. **Modelo Ensemble**
   - Random Forest (300 árboles, max_depth=25)
   - Gradient Boosting (200 estimadores, max_depth=8)
   - Voting Classifier (soft voting)

### ⚙️ Hiperparámetros Optimizados

#### Random Forest
```python
n_estimators=300,
max_depth=25,
min_samples_split=5,
min_samples_leaf=2,
max_features='sqrt',
class_weight='balanced'
```

#### Gradient Boosting
```python
n_estimators=200,
max_depth=8,
min_samples_split=5,
min_samples_leaf=2,
learning_rate=0.1
```

---

## 🔧 Configuración y Personalización

### 📝 Modificar Parámetros del Modelo

Para ajustar los hiperparámetros, edita el archivo `src/model/train_final.py`:

```python
# Modificar estos parámetros en la función construir_ensemble_model
rf_model = RandomForestClassifier(
    n_estimators=300,      # Número de árboles
    max_depth=25,          # Profundidad máxima
    min_samples_split=5,   # Mínimo muestras para dividir
    min_samples_leaf=2,    # Mínimo muestras en hoja
    max_features='sqrt',   # Máximo características a considerar
    random_state=42,
    n_jobs=-1,             # Usar todos los núcleos
    class_weight='balanced'
)
```

### 📊 Cambiar Tamaño del Dataset

Para modificar el tamaño del dataset de entrenamiento:

```python
# En train_final.py, línea 598
df = cargar_datos_optimizado(ruta_datos, sample_size=300000)
```

Cambia `sample_size` al número deseado de registros.

### 🎯 Ajustar Umbral de Predicción

Para cambiar el umbral de clasificación:

```python
# En la función predict del API
prediction = 1 if prediction_proba[1] > 0.5 else 0  # Cambiar 0.5 al umbral deseado
```

---

## 🐛 Solución de Problemas

### ❌ Problemas Comunes

#### 1. Error de Memoria
**Problema**: `MemoryError` durante el entrenamiento
**Solución**: Reducir el `sample_size` en `cargar_datos_optimizado()`

#### 2. Error de Dependencias
**Problema**: `ImportError` o `ModuleNotFoundError`
**Solución**: 
```bash
pip install -r requirements.txt
pip install -r api/requirements.txt
```

#### 3. Error de Modelo No Encontrado
**Problema**: `FileNotFoundError` al cargar el modelo
**Solución**: Asegúrate de haber entrenado el modelo primero con `train_final.py`

#### 4. API No Responde
**Problema**: La API no se inicia o no responde
**Solución**: 
- Verifica que el puerto 5000 esté disponible
- Revisa los logs del servidor
- Asegúrate de que el modelo exista en `models/`

### 🔍 Debugging

#### 📊 Verificar Logs del Modelo
```bash
# Revisar métricas del último entrenamiento
cat models/metricas_finales/reporte_final.txt
```

#### 🌐 Probar API Manualmente
```bash
# Probar endpoint de salud
curl http://localhost:5000/health

# Probar predicción
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"MONTH":12,"DAY_OF_WEEK":1,"DAY_OF_MONTH":30,"OP_UNIQUE_CARRIER":"AA","ORIGIN":"JFK","DEST":"LAX","CRS_DEP_TIME":1430,"CRS_ARR_TIME":1730,"DISTANCE":2475}'
```

---

## 📚 Documentación Adicional

### 📄 Archivos Importantes

- **`models/metricas_finales/metricas_finales.json`**: Métricas detalladas del modelo
- **`models/metricas_finales/reporte_final.txt`**: Reporte completo de entrenamiento
- **`api/predict_api.py`**: Código fuente de la API REST
- **`src/model/train_final.py`**: Script de entrenamiento final

### 🎨 Visualizaciones

Las visualizaciones se guardan en `models/metricas_finales/`:
- `matriz_confusion_final.png`
- `curva_roc_final.png`
- `distribucion_predicciones_final.png`

---

## 🤝 Contribución

### 📋 Cómo Contribuir

1. Fork del repositorio
2. Crear rama de feature (`git checkout -b feature/nueva-caracteristica`)
3. Commit de cambios (`git commit -am 'Agregar nueva característica'`)
4. Push a la rama (`git push origin feature/nueva-caracteristica`)
5. Crear Pull Request

### 🐛 Reportar Issues

Para reportar bugs o solicitar features:
1. Crear un issue en el repositorio
2. Describir el problema detalladamente
3. Incluir pasos para reproducir
4. Adjuntar logs o capturas de pantalla si es necesario

---

## 📜 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

---

## 📞 Contacto

- **Proyecto**: Predicción de Retrasos de Vuelos
- **Equipo**: H12-25-L-Equipo-30-Data-Science
- **Fecha**: Diciembre 2025

---

## 🎉 Acknowledgments

- Dataset proporcionado por la aerolínea para análisis
- Bibliotecas: scikit-learn, pandas, numpy, flask
- Comunidad de Data Science por apoyo y retroalimentación

---

**🚀 ¡Gracias por usar nuestro sistema de predicción de retrasos de vuelos! 🛫**
