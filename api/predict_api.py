"""
API de Predicción de Retrasos de Vuelos

Esta API permite hacer predicciones de retrasos de vuelos utilizando el modelo entrenado.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from typing import Dict, Any, List

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Agregar el directorio src al path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

class FlightDelayPredictor:
    """Clase para manejar las predicciones de retrasos de vuelos."""
    
    def __init__(self, model_path: str = None):
        """Inicializa el predictor cargando el modelo."""
        self.model = None
        self.feature_names = None
        self.model_path = model_path or self._get_default_model_path()
        self.load_model()
    
    def _get_default_model_path(self) -> str:
        """Obtiene la ruta por defecto del modelo."""
        base_dir = Path(__file__).parent.parent
        return str(base_dir / 'models' / 'modelo_retraso_vuelos_final.joblib')
    
    def load_model(self):
        """Carga el modelo entrenado."""
        try:
            logger.info(f"Cargando modelo desde: {self.model_path}")
            self.model = joblib.load(self.model_path)
            
            # Extraer nombres de características del pipeline
            if hasattr(self.model, 'named_steps'):
                preprocessor = self.model.named_steps['preprocesador']
                feature_names = []
                
                # Características numéricas
                if 'num' in preprocessor.named_transformers_:
                    feature_names.extend(
                        preprocessor.named_transformers_['num'].get_feature_names_out()
                    )
                
                # Características categóricas
                if 'cat' in preprocessor.named_transformers_:
                    feature_names.extend(
                        preprocessor.named_transformers_['cat'].get_feature_names_out()
                    )
                
                self.feature_names = feature_names
                logger.info(f"Modelo cargado exitosamente con {len(self.feature_names)} características")
            
        except Exception as e:
            logger.error(f"Error al cargar el modelo: {str(e)}")
            raise
    
    def preprocess_input(self, flight_data: Dict[str, Any]) -> pd.DataFrame:
        """Preprocesa los datos de entrada para la predicción."""
        try:
            # Crear DataFrame con los datos de entrada
            df = pd.DataFrame([flight_data])
            
            # Feature engineering (similar al entrenamiento)
            df['DEP_HOUR'] = (df['CRS_DEP_TIME'] // 100).astype(int)
            df['ARR_HOUR'] = (df['CRS_ARR_TIME'] // 100).astype(int)
            
            # Características cíclicas
            df['DEP_HOUR_SIN'] = np.sin(2 * np.pi * df['DEP_HOUR']/24)
            df['DEP_HOUR_COS'] = np.cos(2 * np.pi * df['DEP_HOUR']/24)
            df['MONTH_SIN'] = np.sin(2 * np.pi * df['MONTH']/12)
            df['MONTH_COS'] = np.cos(2 * np.pi * df['MONTH']/12)
            df['DAY_OF_WEEK_SIN'] = np.sin(2 * np.pi * df['DAY_OF_WEEK']/7)
            df['DAY_OF_WEEK_COS'] = np.cos(2 * np.pi * df['DAY_OF_WEEK']/7)
            
            # Características de tiempo
            df['IS_WEEKEND'] = df['DAY_OF_WEEK'].isin([6, 7]).astype(int)
            df['IS_FRIDAY'] = (df['DAY_OF_WEEK'] == 5).astype(int)
            df['IS_MONDAY'] = (df['DAY_OF_WEEK'] == 1).astype(int)
            
            df['IS_MORNING'] = ((df['DEP_HOUR'] >= 6) & (df['DEP_HOUR'] < 12)).astype(int)
            df['IS_AFTERNOON'] = ((df['DEP_HOUR'] >= 12) & (df['DEP_HOUR'] < 18)).astype(int)
            df['IS_EVENING'] = ((df['DEP_HOUR'] >= 18) & (df['DEP_HOUR'] < 22)).astype(int)
            df['IS_NIGHT'] = ((df['DEP_HOUR'] >= 22) | (df['DEP_HOUR'] < 6)).astype(int)
            
            # Características de distancia
            df['DISTANCE_CATEGORY'] = pd.cut(df['DISTANCE'], 
                                            bins=[0, 500, 1000, 2000, 5000, np.inf],
                                            labels=['Corta', 'Media', 'Larga', 'Muy Larga', 'Ultra Larga'])
            
            # Características de temporada
            df['SEASON'] = pd.cut(df['MONTH'],
                                  bins=[0, 3, 6, 9, 12],
                                  labels=['Invierno', 'Primavera', 'Verano', 'Otoño'])
            
            # Interacciones
            df['HOUR_DISTANCE_INTERACTION'] = df['DEP_HOUR'] * np.log1p(df['DISTANCE'])
            df['WEEKEND_DISTANCE_INTERACTION'] = df['IS_WEEKEND'] * df['DISTANCE']
            df['MONTH_DISTANCE_INTERACTION'] = df['MONTH'] * np.log1p(df['DISTANCE'])
            
            # Categorías de aerolínea
            top_carriers = ['AA', 'DL', 'UA', 'SW', 'WN', 'OO', 'AS', 'B6', 'NK', 'F9']
            df['CARRIER_CATEGORY'] = df['OP_UNIQUE_CARRIER'].apply(
                lambda x: x if x in top_carriers else 'OTHER'
            )
            
            # Categorías de ruta
            df['ROUTE_POPULARITY_CATEGORY'] = 'Normal'  # Valor por defecto
            
            # Tasas de retraso (valores por defecto)
            df['CARRIER_DELAY_RATE'] = 0.17  # Promedio general
            df['ORIGIN_DELAY_RATE'] = 0.17
            df['DEST_DELAY_RATE'] = 0.17
            df['HOUR_DELAY_RATE'] = 0.17
            
            return df
            
        except Exception as e:
            logger.error(f"Error en preprocesamiento: {str(e)}")
            raise
    
    def predict(self, flight_data: Dict[str, Any]) -> Dict[str, Any]:
        """Realiza una predicción de retraso de vuelo."""
        try:
            # Preprocesar datos
            df_processed = self.preprocess_input(flight_data)
            
            # Realizar predicción
            prediction = self.model.predict(df_processed)[0]
            prediction_proba = self.model.predict_proba(df_processed)[0]
            
            # Preparar respuesta
            result = {
                'prediction': int(prediction),
                'probability_delay': float(prediction_proba[1]),
                'probability_no_delay': float(prediction_proba[0]),
                'prediction_label': 'Con Retraso' if prediction == 1 else 'Sin Retraso',
                'confidence': float(max(prediction_proba)),
                'timestamp': datetime.now().isoformat(),
                'flight_info': {
                    'carrier': flight_data.get('OP_UNIQUE_CARRIER'),
                    'origin': flight_data.get('ORIGIN'),
                    'destination': flight_data.get('DEST'),
                    'scheduled_dep_time': flight_data.get('CRS_DEP_TIME'),
                    'distance': flight_data.get('DISTANCE')
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error en predicción: {str(e)}")
            raise

# Inicializar la aplicación Flask
app = Flask(__name__)
CORS(app)

# Inicializar el predictor
predictor = FlightDelayPredictor()

@app.route('/')
def home():
    """Página de bienvenida de la API."""
    return jsonify({
        'message': 'API de Predicción de Retrasos de Vuelos',
        'version': '1.0.0',
        'status': 'active',
        'endpoints': {
            '/': 'Información de la API',
            '/predict': 'POST - Realizar predicción',
            '/health': 'GET - Verificar estado de la API',
            '/docs': 'GET - Documentación'
        }
    })

@app.route('/health')
def health_check():
    """Verifica el estado de la API."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor.model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint para realizar predicciones."""
    try:
        # Validar datos de entrada
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No se proporcionaron datos'}), 400
        
        # Campos requeridos
        required_fields = [
            'MONTH', 'DAY_OF_WEEK', 'DAY_OF_MONTH',
            'OP_UNIQUE_CARRIER', 'ORIGIN', 'DEST',
            'CRS_DEP_TIME', 'CRS_ARR_TIME', 'DISTANCE'
        ]
        
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'error': f'Campos requeridos faltantes: {missing_fields}'
            }), 400
        
        # Realizar predicción
        result = predictor.predict(data)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error en endpoint /predict: {str(e)}")
        return jsonify({
            'error': 'Error interno del servidor',
            'details': str(e)
        }), 500

@app.route('/docs')
def docs():
    """Documentación de la API."""
    return jsonify({
        'title': 'API de Predicción de Retrasos de Vuelos',
        'description': 'API para predecir si un vuelo tendrá un retraso mayor a 15 minutos',
        'version': '1.0.0',
        'endpoints': {
            '/': {
                'method': 'GET',
                'description': 'Información general de la API'
            },
            '/health': {
                'method': 'GET',
                'description': 'Verificar estado de la API'
            },
            '/predict': {
                'method': 'POST',
                'description': 'Realizar predicción de retraso',
                'required_fields': [
                    'MONTH', 'DAY_OF_WEEK', 'DAY_OF_MONTH',
                    'OP_UNIQUE_CARRIER', 'ORIGIN', 'DEST',
                    'CRS_DEP_TIME', 'CRS_ARR_TIME', 'DISTANCE'
                ],
                'example_request': {
                    'MONTH': 12,
                    'DAY_OF_WEEK': 1,
                    'DAY_OF_MONTH': 30,
                    'OP_UNIQUE_CARRIER': 'AA',
                    'ORIGIN': 'JFK',
                    'DEST': 'LAX',
                    'CRS_DEP_TIME': 1430,
                    'CRS_ARR_TIME': 1730,
                    'DISTANCE': 2475
                },
                'example_response': {
                    'prediction': 0,
                    'probability_delay': 0.15,
                    'probability_no_delay': 0.85,
                    'prediction_label': 'Sin Retraso',
                    'confidence': 0.85
                }
            }
        }
    })

@app.errorhandler(404)
def not_found(error):
    """Manejador de error 404."""
    return jsonify({'error': 'Endpoint no encontrado'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Manejador de error 500."""
    return jsonify({'error': 'Error interno del servidor'}), 500

if __name__ == '__main__':
    # Configurar puerto
    port = int(os.environ.get('PORT', 5000))
    
    # Iniciar servidor
    app.run(
        host='0.0.0.0',
        port=port,
        debug=False
    )
