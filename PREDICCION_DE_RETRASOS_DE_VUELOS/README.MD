# Flight Delay Prediction (Oracle Hackathon) — Random Forest + ONNX

Proyecto desarrollado para la **Hackathon de Oracle**.  
El objetivo es **predecir retrasos de vuelos** usando un modelo de **Machine Learning** (Random Forest) entrenado sobre un dataset de vuelos de 2019, y **exportar el modelo al formato ONNX** (requerido para la entrega e interoperabilidad).

---

##  Objetivo

Prediccion de retrasos de un vuelo con información disponible **antes del despegue** (por ejemplo: aerolínea, origen, destino, hora programada, distancia, día/mes), el sistema predice:

- **Clasificación:** si el vuelo tendrá **retraso significativo** (por defecto, retraso ≥ 15 min).

Esto permite:
- anticipar retrasos,
- mejorar la planificación operativa,
- optimizar recursos (puertas, conexiones, atención al cliente).

---

##  Enfoque de Machine Learning

### Modelo
- **Random Forest Classifier** (scikit-learn)

### Por qué Random Forest
- Captura relaciones **no lineales** sin mucha ingeniería manual
- Maneja bien variables categóricas (vía One-Hot Encoding)
- Es robusto a ruido y outliers moderados
- Suele ofrecer buena precisión en datasets tabulares

---

##  Exportación requerida: ONNX

El modelo final (pipeline de preprocesamiento + Random Forest) se **convierte a ONNX** para cumplir los requerimientos de la Hackathon.

- Formato de salida: `models/flight_delay_model.onnx`
- Runtime sugerido para inferencia: `onnxruntime`

> ONNX permite portar el modelo a distintos entornos (cloud, edge, servicios) de manera estandarizada.

---

##  Dataset

Se utiliza el dataset de Kaggle:

- **“2019 Airline Delays and Cancellations”**  
  Autor/Fuente: Kaggle (threnjen)

 Importante:
- El dataset **NO se sube al repositorio** (por tamaño/licencia).
- Se descarga automáticamente usando `kagglehub`.

---

##  Preprocesamiento (reducción de ruido)

Para minimizar ruido y evitar sesgos, se aplican pasos típicos:

1. **Filtrado de vuelos cancelados** (`CANCELLED == 0`)
2. (Opcional) Filtrado de vuelos desviados (`DIVERTED == 0`)
3. Eliminación/imputación de nulos en variables relevantes
4. Creación del target:
   - `DELAY15 = 1` si `DEP_DELAY >= 15`
   - `DELAY15 = 0` si `DEP_DELAY < 15`
5. Transformación de hora programada:
   - `CRS_DEP_TIME` (HHMM) → minutos del día y/o bloque horario
6. Codificación de categóricas:
   - One-Hot Encoding con `handle_unknown="ignore"`

---

##  Estructura  del proyecto
Se estructura el proyecto de la siguiente manera:
Preparación/Limpieza de datos (offline) → genera un dataset “procesado” con el menor ruido posible.

Entrenamiento del modelo → consume el dataset procesado y entrena/exporta ONNX.
H12-25-L-Equipo-30-Data-Science/
├── data/
│   ├── raw/                 # ✅ dataset original descargado
│   └── processed/           # ✅ dataset limpio listo para entrenar
├── models/                  # ✅ modelos exportados (ej: ONNX)
├── notebooks/               # opcional
├── src/
│   ├── data_prep/
│   │   ├── __init__.py
│   │   ├── cleaning.py
│   │   ├── features.py
│   │   ├── quality.py
│   │   └── make_dataset.py  # ✅ aquí se hace la limpieza
│   └── model/
│       └── train.py         # (si ya lo tienes)
├── requirements.txt
├── README.md
└── .gitignore



