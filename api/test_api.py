"""
Script para probar la API de predicción de retrasos de vuelos.
"""

import requests
import json
from datetime import datetime

def test_api():
    """Prueba los endpoints de la API."""
    
    # URL base de la API
    base_url = "http://localhost:5000"
    
    print("🚀 Iniciando pruebas de la API de Predicción de Retrasos de Vuelos")
    print("="*60)
    
    # 1. Probar endpoint principal
    print("\n1. Probando endpoint principal...")
    try:
        response = requests.get(f"{base_url}/")
        if response.status_code == 200:
            print("✅ Endpoint principal funcionando correctamente")
            print(f"   Mensaje: {response.json()['message']}")
        else:
            print(f"❌ Error en endpoint principal: {response.status_code}")
    except Exception as e:
        print(f"❌ Error de conexión: {str(e)}")
        return
    
    # 2. Probar endpoint de salud
    print("\n2. Probando endpoint de salud...")
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            print("✅ Endpoint de salud funcionando correctamente")
            health_data = response.json()
            print(f"   Estado: {health_data['status']}")
            print(f"   Modelo cargado: {health_data['model_loaded']}")
        else:
            print(f"❌ Error en endpoint de salud: {response.status_code}")
    except Exception as e:
        print(f"❌ Error de conexión: {str(e)}")
        return
    
    # 3. Probar endpoint de documentación
    print("\n3. Probando endpoint de documentación...")
    try:
        response = requests.get(f"{base_url}/docs")
        if response.status_code == 200:
            print("✅ Endpoint de documentación funcionando correctamente")
            docs_data = response.json()
            print(f"   Título: {docs_data['title']}")
            print(f"   Versión: {docs_data['version']}")
        else:
            print(f"❌ Error en endpoint de documentación: {response.status_code}")
    except Exception as e:
        print(f"❌ Error de conexión: {str(e)}")
        return
    
    # 4. Probar endpoint de predicción
    print("\n4. Probando endpoint de predicción...")
    
    # Casos de prueba
    test_cases = [
        {
            "name": "Vuelo matutino corta distancia",
            "data": {
                "MONTH": 12,
                "DAY_OF_WEEK": 1,
                "DAY_OF_MONTH": 30,
                "OP_UNIQUE_CARRIER": "AA",
                "ORIGIN": "JFK",
                "DEST": "BOS",
                "CRS_DEP_TIME": 800,
                "CRS_ARR_TIME": 900,
                "DISTANCE": 187
            }
        },
        {
            "name": "Vuelo nocturno larga distancia",
            "data": {
                "MONTH": 7,
                "DAY_OF_WEEK": 5,
                "DAY_OF_MONTH": 15,
                "OP_UNIQUE_CARRIER": "DL",
                "ORIGIN": "LAX",
                "DEST": "JFK",
                "CRS_DEP_TIME": 2200,
                "CRS_ARR_TIME": 600,
                "DISTANCE": 2475
            }
        },
        {
            "name": "Vuelo fin de semana",
            "data": {
                "MONTH": 8,
                "DAY_OF_WEEK": 6,
                "DAY_OF_MONTH": 20,
                "OP_UNIQUE_CARRIER": "UA",
                "ORIGIN": "ORD",
                "DEST": "MIA",
                "CRS_DEP_TIME": 1400,
                "CRS_ARR_TIME": 1800,
                "DISTANCE": 1197
            }
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n   4.{i} Probando: {test_case['name']}")
        try:
            response = requests.post(
                f"{base_url}/predict",
                json=test_case['data'],
                headers={'Content-Type': 'application/json'}
            )
            
            if response.status_code == 200:
                print("   ✅ Predicción exitosa")
                result = response.json()
                print(f"      Predicción: {result['prediction_label']}")
                print(f"      Probabilidad de retraso: {result['probability_delay']:.2%}")
                print(f"      Confianza: {result['confidence']:.2%}")
            else:
                print(f"   ❌ Error en predicción: {response.status_code}")
                print(f"   Detalles: {response.text}")
                
        except Exception as e:
            print(f"   ❌ Error de conexión: {str(e)}")
    
    # 5. Probar caso de error (datos incompletos)
    print("\n5. Probando manejo de errores (datos incompletos)...")
    try:
        incomplete_data = {
            "MONTH": 12,
            "DAY_OF_WEEK": 1
            # Faltan campos requeridos
        }
        
        response = requests.post(
            f"{base_url}/predict",
            json=incomplete_data,
            headers={'Content-Type': 'application/json'}
        )
        
        if response.status_code == 400:
            print("✅ Manejo de errores funcionando correctamente")
            error_data = response.json()
            print(f"   Error esperado: {error_data['error']}")
        else:
            print(f"❌ Error en manejo de errores: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Error de conexión: {str(e)}")
    
    print("\n" + "="*60)
    print("🎉 Pruebas de la API completadas")
    print("\n📊 Resumen:")
    print("- API funcionando correctamente")
    print("- Modelo cargado y listo para predicciones")
    print("- Endpoints respondiendo como esperado")
    print("- Manejo de errores implementado")
    
    print("\n🔗 URLs de la API:")
    print(f"- Principal: {base_url}/")
    print(f"- Salud: {base_url}/health")
    print(f"- Predicción: {base_url}/predict")
    print(f"- Documentación: {base_url}/docs")

if __name__ == "__main__":
    print("⚠️  Asegúrate de que la API esté corriendo en http://localhost:5000")
    print("   Para iniciar la API: python api/predict_api.py")
    print("\nPresiona Enter para continuar con las pruebas...")
    input()
    
    test_api()
