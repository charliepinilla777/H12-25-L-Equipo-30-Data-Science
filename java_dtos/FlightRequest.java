/**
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
