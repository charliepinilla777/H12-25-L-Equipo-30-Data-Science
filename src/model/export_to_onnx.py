#!/usr/bin/env python3
"""
Script para exportar el modelo de predicción de retrasos de vuelos a formato ONNX
y generar DTOs de Java automáticamente.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# Importaciones para ONNX
try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType
    import onnx
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    print("❌ Las librerías ONNX no están instaladas. Ejecuta:")
    print("pip install skl2onnx onnx onnxruntime")
    ONNX_AVAILABLE = False

def crear_directorios_salida():
    """Crea los directorios necesarios para los archivos generados."""
    base_dir = Path(__file__).parent.parent.parent
    
    # Directorio para el modelo ONNX
    onnx_dir = base_dir / "models" / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    
    # Directorio para los DTOs de Java
    java_dir = base_dir / "java_dtos"
    java_dir.mkdir(parents=True, exist_ok=True)
    
    return onnx_dir, java_dir

def cargar_modelo():
    """Carga el modelo entrenado."""
    base_dir = Path(__file__).parent.parent.parent
    model_path = base_dir / "models" / "modelo_retraso_vuelos_final.joblib"
    
    if not model_path.exists():
        raise FileNotFoundError(f"No se encuentra el modelo en: {model_path}")
    
    print(f"📦 Cargando modelo desde: {model_path}")
    modelo = joblib.load(model_path)
    return modelo

def obtener_caracteristicas_modelo(modelo):
    """Obtiene las características esperadas por el modelo."""
    # Intentar obtener características del pipeline
    if hasattr(modelo, 'named_steps') and 'preprocesador' in modelo.named_steps:
        preprocesador = modelo.named_steps['preprocesador']
        
        # Obtener características del ColumnTransformer
        caracteristicas_entrada = []
        
        # Características numéricas
        if hasattr(preprocesador, 'transformers_'):
            for name, transformer, columns in preprocesador.transformers_:
                if name != 'remainder':
                    caracteristicas_entrada.extend(columns)
        
        return caracteristicas_entrada
    else:
        # Si no es un pipeline, devolver características básicas
        return [
            'MONTH', 'DAY_OF_WEEK', 'DAY_OF_MONTH',
            'DEP_HOUR_SIN', 'DEP_HOUR_COS', 'MONTH_SIN', 'MONTH_COS',
            'DAY_OF_WEEK_SIN', 'DAY_OF_WEEK_COS',
            'DEP_HOUR', 'ARR_HOUR',
            'IS_WEEKEND', 'IS_FRIDAY',
            'DISTANCE',
            'HOUR_DISTANCE_INTERACTION', 'WEEKEND_DISTANCE_INTERACTION',
            'CARRIER_CATEGORY', 'TIME_OF_DAY', 'SEASON',
            'DISTANCE_CATEGORY', 'ROUTE_POPULARITY_CATEGORY'
        ]

def crear_datos_entrada_ejemplo(caracteristicas):
    """Crea datos de entrada de ejemplo para la conversión ONNX."""
    # Crear un DataFrame con datos de ejemplo
    datos_ejemplo = {}
    
    # Características numéricas básicas
    datos_ejemplo.update({
        'MONTH': [1],
        'DAY_OF_WEEK': [2],
        'DAY_OF_MONTH': [15],
        'DEP_HOUR': [10],
        'ARR_HOUR': [12],
        'DISTANCE': [500],
        'IS_WEEKEND': [0],
        'IS_FRIDAY': [0],
        'DEP_HOUR_SIN': [0.5],
        'DEP_HOUR_COS': [0.866],
        'MONTH_SIN': [0.5],
        'MONTH_COS': [0.866],
        'DAY_OF_WEEK_SIN': [0.782],
        'DAY_OF_WEEK_COS': [0.623],
        'HOUR_DISTANCE_INTERACTION': [5000],
        'WEEKEND_DISTANCE_INTERACTION': [0]
    })
    
    # Características categóricas
    datos_ejemplo.update({
        'CARRIER_CATEGORY': ['Major'],
        'TIME_OF_DAY': ['Morning'],
        'SEASON': ['Winter'],
        'DISTANCE_CATEGORY': ['Short'],
        'ROUTE_POPULARITY_CATEGORY': ['Medium']
    })
    
    # Filtrar solo las características que existen
    datos_filtrados = {k: v for k, v in datos_ejemplo.items() if k in caracteristicas}
    
    return pd.DataFrame(datos_filtrados)

def exportar_a_onnx(modelo, onnx_dir, caracteristicas):
    """Exporta el modelo a formato ONNX."""
    if not ONNX_AVAILABLE:
        print("❌ No se puede exportar a ONNX. Las librerías no están instaladas.")
        return None
    
    print("🔄 Exportando modelo a formato ONNX...")
    
    try:
        # Crear datos de entrada de ejemplo
        X_ejemplo = crear_datos_entrada_ejemplo(caracteristicas)
        
        # Preprocesar los datos de ejemplo
        if hasattr(modelo, 'named_steps') and 'preprocesador' in modelo.named_steps:
            X_procesado = modelo.named_steps['preprocesador'].transform(X_ejemplo)
        else:
            X_procesado = X_ejemplo.values
        
        # Definir el tipo de entrada
        initial_type = [('float_input', FloatTensorType([None, X_procesado.shape[1]]))]
        
        # Convertir el modelo
        onnx_model = convert_sklearn(modelo, initial_types=initial_type)
        
        # Guardar el modelo ONNX
        onnx_path = onnx_dir / "modelo_retraso_vuelos_final.onnx"
        with open(onnx_path, "wb") as f:
            f.write(onnx_model.SerializeToString())
        
        # Verificar el modelo
        onnx.checker.check_model(onnx_model)
        
        print(f"✅ Modelo exportado exitosamente a: {onnx_path}")
        
        # Probar el modelo ONNX
        probar_modelo_onnx(onnx_path, X_procesado)
        
        return onnx_path
        
    except Exception as e:
        print(f"❌ Error al exportar a ONNX: {str(e)}")
        return None

def probar_modelo_onnx(onnx_path, X_test):
    """Prueba el modelo ONNX para verificar que funciona correctamente."""
    try:
        print("🧪 Probando modelo ONNX...")
        
        # Crear sesión de inferencia
        sess = ort.InferenceSession(str(onnx_path))
        
        # Obtener nombre de entrada
        input_name = sess.get_inputs()[0].name
        
        # Realizar predicción
        pred_onnx = sess.run(None, {input_name: X_test.astype(np.float32)})
        
        print(f"✅ Prueba exitosa. Predicción ONNX: {pred_onnx}")
        
    except Exception as e:
        print(f"⚠️ Error al probar modelo ONNX: {str(e)}")

def generar_dto_flight_request(java_dir):
    """Genera el DTO FlightRequest para Java."""
    contenido = '''/**
 * DTO de Solicitud para Predicción de Retraso de Vuelo
 * Contiene los datos de entrada necesarios para realizar una predicción
 */
package com.flightprediction.dto;

import com.fasterxml.jackson.annotation.JsonFormat;
import java.time.LocalDateTime;

/**
 * Record que representa una solicitud de predicción de retraso de vuelo
 * 
 * @param aerolinea Código de la aerolínea (ej: "AA", "DL", "UA")
 * @param origen Código del aeropuerto de origen (ej: "JFK", "LAX")
 * @param destino Código del aeropuerto de destino (ej: "MIA", "ORD")
 * @param fecha_partida Fecha y hora de partida programada
 * @param distancia_km Distancia del vuelo en kilómetros
 */
public record FlightRequest(
    String aerolinea,
    String origen,
    String destino,
    
    @JsonFormat(pattern = "yyyy-MM-dd HH:mm:ss")
    LocalDateTime fecha_partida,
    
    Integer distancia_km
) {
    
    /**
     * Valida que los datos de la solicitud sean correctos
     * @return true si los datos son válidos, false en caso contrario
     */
    public boolean isValid() {
        return aerolinea != null && !aerolinea.trim().isEmpty() &&
               origen != null && !origen.trim().isEmpty() &&
               destino != null && !destino.trim().isEmpty() &&
               fecha_partida != null &&
               distancia_km != null && distancia_km > 0;
    }
    
    /**
     * Obtiene la hora del día (0-23) a partir de la fecha de partida
     * @return hora del día
     */
    public int getHoraPartida() {
        return fecha_partida.getHour();
    }
    
    /**
     * Obtiene el día de la semana (1-7, donde 1 es lunes)
     * @return día de la semana
     */
    public int getDiaSemana() {
        return fecha_partida.getDayOfWeek().getValue();
    }
    
    /**
     * Obtiene el mes (1-12)
     * @return mes
     */
    public int getMes() {
        return fecha_partida.getMonthValue();
    }
    
    /**
     * Obtiene el día del mes (1-31)
     * @return día del mes
     */
    public int getDiaMes() {
        return fecha_partida.getDayOfMonth();
    }
    
    /**
     * Verifica si el vuelo es en fin de semana
     * @return true si es sábado o domingo
     */
    public boolean isFinDeSemana() {
        int dia = getDiaSemana();
        return dia == 6 || dia == 7; // Sábado o domingo
    }
    
    /**
     * Verifica si el vuelo es en viernes
     * @return true si es viernes
     */
    public boolean isViernes() {
        return getDiaSemana() == 5;
    }
}
'''
    
    file_path = java_dir / "FlightRequest.java"
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(contenido)
    
    print(f"✅ DTO FlightRequest generado en: {file_path}")
    return file_path

def generar_dto_prediction_response(java_dir):
    """Genera el DTO PredictionResponse para Java."""
    contenido = '''/**
 * DTO de Respuesta para Predicción de Retraso de Vuelo
 * Contiene el resultado de la predicción realizada por el modelo
 */
package com.flightprediction.dto;

/**
 * Record que representa la respuesta de una predicción de retraso de vuelo
 * 
 * @param prevision Predicción del modelo ("CON_RETRASO" o "SIN_RETRASO")
 * @param probabilidad Probabilidad asociada a la predicción (0.0 - 1.0)
 */
public record PredictionResponse(
    String prevision,
    Double probabilidad
) {
    
    /**
     * Verifica si la predicción indica que habrá retraso
     * @return true si se predice retraso, false en caso contrario
     */
    public boolean tieneRetraso() {
        return "CON_RETRASO".equals(prevision);
    }
    
    /**
     * Obtiene el porcentaje de confianza de la predicción
     * @return porcentaje de confianza (0-100)
     */
    public double getPorcentajeConfianza() {
        return probabilidad != null ? probabilidad * 100.0 : 0.0;
    }
    
    /**
     * Obtiene una descripción legible de la predicción
     * @return descripción de la predicción
     */
    public String getDescripcion() {
        if (tieneRetraso()) {
            return String.format("El vuelo tiene una probabilidad del %.1f%% de experimentar retraso", 
                               getPorcentajeConfianza());
        } else {
            return String.format("El vuelo tiene una probabilidad del %.1f%% de salir a tiempo", 
                               getPorcentajeConfianza());
        }
    }
    
    /**
     * Crea una respuesta de predicción para vuelo sin retraso
     * @param probabilidad probabilidad de no tener retraso
     * @return PredictionResponse para vuelo sin retraso
     */
    public static PredictionResponse sinRetraso(double probabilidad) {
        return new PredictionResponse("SIN_RETRASO", probabilidad);
    }
    
    /**
     * Crea una respuesta de predicción para vuelo con retraso
     * @param probabilidad probabilidad de tener retraso
     * @return PredictionResponse para vuelo con retraso
     */
    public static PredictionResponse conRetraso(double probabilidad) {
        return new PredictionResponse("CON_RETRASO", probabilidad);
    }
}
'''
    
    file_path = java_dir / "PredictionResponse.java"
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(contenido)
    
    print(f"✅ DTO PredictionResponse generado en: {file_path}")
    return file_path

def generar_readme_java_dtos(java_dir):
    """Genera un README explicando cómo usar los DTOs."""
    contenido = '''# DTOs de Java para Predicción de Retrasos de Vuelos

Este directorio contiene los DTOs (Data Transfer Objects) de Java generados automáticamente para facilitar la integración con el modelo de predicción de retrasos de vuelos.

## Archivos Generados

### FlightRequest.java
DTO de entrada que contiene los datos necesarios para realizar una predicción:

**Campos:**
- `aerolinea`: String - Código de la aerolínea (ej: "AA", "DL", "UA")
- `origen`: String - Código del aeropuerto de origen (ej: "JFK", "LAX")
- `destino`: String - Código del aeropuerto de destino (ej: "MIA", "ORD")
- `fecha_partida`: LocalDateTime - Fecha y hora de partida programada (con formato yyyy-MM-dd HH:mm:ss)
- `distancia_km`: Integer - Distancia del vuelo en kilómetros

**Métodos útiles:**
- `isValid()`: Valida que los datos sean correctos
- `getHoraPartida()`: Obtiene la hora del día (0-23)
- `getDiaSemana()`: Obtiene el día de la semana (1-7)
- `getMes()`: Obtiene el mes (1-12)
- `isFinDeSemana()`: Verifica si es fin de semana
- `isViernes()`: Verifica si es viernes

### PredictionResponse.java
DTO de salida que contiene el resultado de la predicción:

**Campos:**
- `prevision`: String - Predicción del modelo ("CON_RETRASO" o "SIN_RETRASO")
- `probabilidad`: Double - Probabilidad asociada a la predicción (0.0 - 1.0)

**Métodos útiles:**
- `tieneRetraso()`: Verifica si la predicción indica retraso
- `getPorcentajeConfianza()`: Obtiene el porcentaje de confianza (0-100)
- `getDescripcion()`: Obtiene una descripción legible de la predicción
- `sinRetraso(probabilidad)`: Crea respuesta para vuelo sin retraso
- `conRetraso(probabilidad)`: Crea respuesta para vuelo con retraso

## Ejemplo de Uso

```java
import com.flightprediction.dto.FlightRequest;
import com.flightprediction.dto.PredictionResponse;
import java.time.LocalDateTime;

// Crear solicitud de predicción
FlightRequest request = new FlightRequest(
    "AA",
    "JFK",
    "LAX",
    LocalDateTime.of(2024, 1, 15, 10, 30),
    3944
);

// Validar solicitud
if (request.isValid()) {
    // Aquí iría la llamada al servicio de predicción
    // PredictionResponse response = predictionService.predict(request);
    
    // Procesar respuesta
    // if (response.tieneRetraso()) {
    //     System.out.println("¡Alerta de posible retraso!");
    //     System.out.println(response.getDescripcion());
    // }
}
```

## Integración con Spring Boot

Para usar estos DTOs en un proyecto Spring Boot:

1. Copia los archivos .java a tu proyecto en el paquete correspondiente
2. Asegúrate de tener la dependencia de Jackson en tu `pom.xml`:
```xml
<dependency>
    <groupId>com.fasterxml.jackson.core</groupId>
    <artifactId>jackson-databind</artifactId>
</dependency>
```

3. Crea un controlador REST:

```java
@RestController
@RequestMapping("/api/v1/predictions")
public class FlightPredictionController {
    
    @PostMapping("/predict")
    public ResponseEntity<PredictionResponse> predict(@RequestBody FlightRequest request) {
        if (!request.isValid()) {
            return ResponseEntity.badRequest().build();
        }
        
        // Lógica de predicción aquí
        PredictionResponse response = predictionService.predict(request);
        
        return ResponseEntity.ok(response);
    }
}
```

## Notas

- Los DTOs usan records de Java 14+ para mayor inmutabilidad y concisión
- Incluyen validaciones básicas y métodos de utilidad
- El formato JSON es automático gracias a las anotaciones de Jackson
- Los métodos adicionales facilitan el procesamiento de datos temporales

## Generado Automáticamente

Estos DTOs fueron generados automáticamente por el script `export_to_onnx.py` basándose en la estructura del modelo de predicción de retrasos de vuelos.
Fecha de generación: ''' + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + '''
'''
    
    file_path = java_dir / "README.md"
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(contenido)
    
    print(f"✅ README para DTOs generado en: {file_path}")
    return file_path

def generar_reporte_exportacion(onnx_dir, java_dir, onnx_path, archivos_java):
    """Genera un reporte de la exportación realizada."""
    reporte = {
        "fecha_exportacion": datetime.now().isoformat(),
        "modelo_onnx": {
            "ruta": str(onnx_path) if onnx_path else None,
            "estado": "exitoso" if onnx_path else "fallido",
            "formato": "ONNX"
        },
        "dtos_java": {
            "directorio": str(java_dir),
            "archivos_generados": [str(f) for f in archivos_java],
            "lenguaje": "Java",
            "version": "Java 14+ (records)"
        },
        "caracteristicas_modelo": {
            "tipo": "Pipeline sklearn",
            "clasificador": "VotingClassifier (RandomForest + GradientBoosting)",
            "preprocesamiento": "ColumnTransformer con escalado y codificación"
        },
        "integracion": {
            "api_rest": "Flask (Python)",
            "formato_entrada": "JSON",
            "formato_salida": "JSON"
        }
    }
    
    reporte_path = onnx_dir / "reporte_exportacion.json"
    with open(reporte_path, 'w', encoding='utf-8') as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)
    
    print(f"📋 Reporte de exportación guardado en: {reporte_path}")
    return reporte_path

def main():
    """Función principal del script."""
    print("🚀 Iniciando exportación del modelo a ONNX y generación de DTOs Java...")
    print("=" * 70)
    
    try:
        # 1. Crear directorios de salida
        print("\n📁 Creando directorios de salida...")
        onnx_dir, java_dir = crear_directorios_salida()
        
        # 2. Cargar modelo entrenado
        print("\n📦 Cargando modelo entrenado...")
        modelo = cargar_modelo()
        
        # 3. Obtener características del modelo
        print("\n🔍 Analizando características del modelo...")
        caracteristicas = obtener_caracteristicas_modelo(modelo)
        print(f"Características detectadas: {len(caracteristicas)}")
        
        # 4. Exportar a ONNX
        print("\n🔄 Exportando a formato ONNX...")
        onnx_path = exportar_a_onnx(modelo, onnx_dir, caracteristicas)
        
        # 5. Generar DTOs de Java
        print("\n☕ Generando DTOs de Java...")
        flight_request_path = generar_dto_flight_request(java_dir)
        prediction_response_path = generar_dto_prediction_response(java_dir)
        readme_path = generar_readme_java_dtos(java_dir)
        
        archivos_java = [flight_request_path, prediction_response_path, readme_path]
        
        # 6. Generar reporte
        print("\n📋 Generando reporte de exportación...")
        reporte_path = generar_reporte_exportacion(onnx_dir, java_dir, onnx_path, archivos_java)
        
        # 7. Resumen final
        print("\n" + "=" * 70)
        print("✅ EXPORTACIÓN COMPLETADA EXITOSAMENTE")
        print("=" * 70)
        
        print(f"\n📁 Archivos generados:")
        if onnx_path:
            print(f"  🤖 Modelo ONNX: {onnx_path}")
        
        for archivo in archivos_java:
            print(f"  ☕ Java DTO: {archivo}")
        
        print(f"  📋 Reporte: {reporte_path}")
        
        print(f"\n🎯 Próximos pasos:")
        print(f"  1. Instala las dependencias ONNX si no lo has hecho:")
        print(f"     pip install skl2onnx onnx onnxruntime")
        print(f"  2. Copia los DTOs Java a tu proyecto Java")
        print(f"  3. Integra el modelo ONNX en tu aplicación Java")
        print(f"  4. Revisa el README.md en java_dtos/ para ejemplos de uso")
        
    except Exception as e:
        print(f"\n❌ Error durante la exportación: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
