# DTOs de Java para Predicción de Retrasos de Vuelos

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
Fecha de generación: 2026-01-05 07:20:26
