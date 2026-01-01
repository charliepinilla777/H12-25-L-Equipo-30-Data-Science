# 🌐 API de Predicción de Retrasos de Vuelos

## 🚀 Inicio Rápido

### 1. Instalar Dependencias
```bash
pip install -r requirements.txt
```

### 2. Iniciar la API
```bash
python predict_api.py
```
La API se iniciará en `http://localhost:5000`

### 3. Probar la API
```bash
python test_api.py
```

## 📋 Endpoints

### 🔍 GET `/`
Información general de la API

### 💓 GET `/health`
Verificar estado de la API

### 📚 GET `/docs`
Documentación completa

### 🔮 POST `/predict`
Realizar predicción de retraso

#### Campos Requeridos:
- `MONTH` (1-12): Mes del vuelo
- `DAY_OF_WEEK` (1-7): Día de la semana (1=Lunes, 7=Domingo)
- `DAY_OF_MONTH` (1-31): Día del mes
- `OP_UNIQUE_CARRIER`: Código de la aerolínea (ej: "AA", "DL", "UA")
- `ORIGIN`: Código del aeropuerto de origen (ej: "JFK", "LAX")
- `DEST`: Código del aeropuerto de destino (ej: "BOS", "MIA")
- `CRS_DEP_TIME` (HHMM): Hora programada de salida (ej: 1430 = 2:30 PM)
- `CRS_ARR_TIME` (HHMM): Hora programada de llegada
- `DISTANCE`: Distancia del vuelo en millas

#### Ejemplo de Solicitud:
```json
{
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
```

#### Ejemplo de Respuesta:
```json
{
    "prediction": 0,
    "probability_delay": 0.15,
    "probability_no_delay": 0.85,
    "prediction_label": "Sin Retraso",
    "confidence": 0.85,
    "timestamp": "2025-12-30T10:52:00",
    "flight_info": {
        "carrier": "AA",
        "origin": "JFK",
        "destination": "LAX",
        "scheduled_dep_time": 1430,
        "distance": 2475
    }
}
```

## 🧪 Ejemplos de Uso

### Python
```python
import requests

url = "http://localhost:5000/predict"
data = {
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

response = requests.post(url, json=data)
result = response.json()
print(f"Predicción: {result['prediction_label']}")
```

### cURL
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "MONTH": 12,
    "DAY_OF_WEEK": 1,
    "DAY_OF_MONTH": 30,
    "OP_UNIQUE_CARRIER": "AA",
    "ORIGIN": "JFK",
    "DEST": "LAX",
    "CRS_DEP_TIME": 1430,
    "CRS_ARR_TIME": 1730,
    "DISTANCE": 2475
  }'
```

### JavaScript
```javascript
fetch('http://localhost:5000/predict', {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
    },
    body: JSON.stringify({
        MONTH: 12,
        DAY_OF_WEEK: 1,
        DAY_OF_MONTH: 30,
        OP_UNIQUE_CARRIER: "AA",
        ORIGIN: "JFK",
        DEST: "LAX",
        CRS_DEP_TIME: 1430,
        CRS_ARR_TIME: 1730,
        DISTANCE: 2475
    })
})
.then(response => response.json())
.then(data => console.log('Predicción:', data.prediction_label));
```

## 🔧 Configuración

### Cambiar Puerto
```bash
export PORT=8080
python predict_api.py
```

### Usar Modelo Diferente
Edita `predict_api.py` y cambia la línea:
```python
model_path = "path/to/tu/modelo.joblib"
```

## 🐛 Solución de Problemas

### Error: Modelo no encontrado
Asegúrate de que el modelo exista en `../models/modelo_retraso_vuelos_final.joblib`

### Error: Conexión rechazada
Verifica que la API esté corriendo y el puerto esté disponible

### Error: Campos faltantes
Asegúrate de incluir todos los campos requeridos en la solicitud

## 📊 Métricas del Modelo

- **Exactitud**: 82.59%
- **Precisión**: 77.74%
- **Sensibilidad**: 82.59%
- **F1-Score**: 77.13%

## 📞 Soporte

Para más información, consulta el README.md principal del proyecto.
