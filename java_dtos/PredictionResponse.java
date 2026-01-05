/**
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
