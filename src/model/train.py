"""
Entrenamiento del modelo de predicción de retrasos de vuelos.

Este módulo contiene el pipeline de entrenamiento para el modelo de predicción de retrasos de vuelos.
Incluye generación de métricas y visualizaciones detalladas.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# import scikitplot as skplt  # Comentado por compatibilidad
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from joblib import dump, load

# Configuración de estilo para las gráficas
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.bbox'] = 'tight'

def cargar_datos(ruta_datos):
    """Carga los datos de vuelos procesados."""
    print(f"Cargando datos desde {ruta_datos}...")
    return pd.read_parquet(ruta_datos)

def preparar_caracteristicas(df):
    """Prepara las características y la variable objetivo."""
    print("\n📊 Preparando características...")
    
    # Hacer una copia para no modificar el DataFrame original
    df = df.copy()
    
    # 1. Definir la variable objetivo
    objetivo = 'DEP_DEL15'
    
    # 2. Tomar una muestra más pequeña para evitar problemas de memoria
    print("🔄 Tomando una muestra del conjunto de datos para optimizar memoria...")
    df_sample = df.sample(n=100000, random_state=42)  # 100k registros
    print(f"- Tamaño de la muestra: {len(df_sample):,} registros")
    
    # 3. Seleccionar características iniciales (reducidas para evitar one-hot encoding masivo)
    caracteristicas = [
        # Características temporales
        'MONTH', 'DAY_OF_WEEK',
        # Información básica del vuelo
        'OP_UNIQUE_CARRIER',
        # Tiempos programados
        'CRS_DEP_TIME',
        # Distancia
        'DISTANCE'
    ]
    
    # 4. Crear nuevas características
    # Extraer hora del día de CRS_DEP_TIME (formato HHMM)
    df_sample['DEP_HOUR'] = (df_sample['CRS_DEP_TIME'] // 100).astype(int)
    df_sample['DEP_HOUR_SIN'] = np.sin(2 * np.pi * df_sample['DEP_HOUR']/24)
    df_sample['DEP_HOUR_COS'] = np.cos(2 * np.pi * df_sample['DEP_HOUR']/24)
    
    # Crear bandera de fin de semana (sábado o domingo)
    df_sample['IS_WEEKEND'] = df_sample['DAY_OF_WEEK'].isin([6, 7]).astype(int)
    
    # Agregar las nuevas características a la lista
    nuevas_caracteristicas = ['DEP_HOUR', 'DEP_HOUR_SIN', 'DEP_HOUR_COS', 'IS_WEEKEND']
    caracteristicas.extend(nuevas_caracteristicas)
    
    # 5. Filtrar solo las columnas existentes
    caracteristicas = [f for f in caracteristicas if f in df_sample.columns]
    
    # 6. Seleccionar características y objetivo
    X = df_sample[caracteristicas]
    y = df_sample[objetivo].fillna(0).astype(int)  # Convertir a entero y llenar NAs con 0
    
    # 7. Información sobre los datos
    print(f"\n📋 Información del conjunto de datos:")
    print(f"- Total de registros: {len(X):,}")
    print(f"- Porcentaje de vuelos con retraso: {y.mean():.2%}")
    print(f"- Características seleccionadas: {len(caracteristicas)}")
    
    return X, y, caracteristicas

def construir_modelo(caracteristicas_numericas, caracteristicas_categoricas):
    """Construye y devuelve un pipeline de aprendizaje automático."""
    print("\n🔧 Construyendo el pipeline del modelo...")
    
    # 1. Definir transformadores
    transformador_numerico = Pipeline(steps=[
        ('escalador', StandardScaler())
    ])
    
    transformador_categorico = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', sparse_output=False))
    ])
    
    # 2. Combinar transformadores
    preprocesador = ColumnTransformer(
        transformers=[
            ('num', transformador_numerico, caracteristicas_numericas),
            ('cat', transformador_categorico, caracteristicas_categoricas)
        ]
    )
    
    # 3. Crear pipeline completo
    pipeline = Pipeline(steps=[
        ('preprocesador', preprocesador),
        ('clasificador', RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            class_weight='balanced',
            verbose=1
        ))
    ])
    
    return pipeline

def calcular_metricas(y_real, y_pred, y_prob, etiquetas_clases):
    """Calcula y devuelve un diccionario con varias métricas de evaluación."""
    # Métricas básicas
    exactitud = accuracy_score(y_real, y_pred)
    precision = precision_score(y_real, y_pred, average='weighted')
    recall = recall_score(y_real, y_pred, average='weighted')
    f1 = f1_score(y_real, y_pred, average='weighted')
    
    # ROC AUC (para clasificación binaria)
    if len(etiquetas_clases) == 2:
        roc_auc = roc_auc_score(y_real, y_prob[:, 1])
    else:
        roc_auc = roc_auc_score(y_real, y_prob, multi_class='ovr')
    
    # Reporte de clasificación
    reporte = classification_report(y_real, y_pred, target_names=etiquetas_clases, output_dict=True)
    
    # Matriz de confusión
    matriz_confusion = confusion_matrix(y_real, y_pred)
    
    return {
        'exactitud': exactitud,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'reporte': reporte,
        'matriz_confusion': matriz_confusion.tolist()
    }

def guardar_metricas(metricas, directorio_metricas, nombre_archivo='metricas.json'):
    """Guarda las métricas en un archivo JSON."""
    directorio_metricas.mkdir(parents=True, exist_ok=True)
    ruta_metricas = directorio_metricas / nombre_archivo
    
    # Preparar el diccionario para guardar
    metricas_guardar = metricas.copy()
    
    # Guardar en archivo
    with open(ruta_metricas, 'w') as f:
        json.dump(metricas_guardar, f, indent=4)
    
    print(f"\n📊 Métricas guardadas en: {ruta_metricas}")
    return ruta_metricas

def guardar_modelo(modelo, directorio_salida, nombre_archivo='modelo_retraso_vuelos.joblib'):
    """Guarda el modelo entrenado."""
    directorio_salida.mkdir(parents=True, exist_ok=True)
    ruta_modelo = directorio_salida / nombre_archivo
    dump(modelo, ruta_modelo)
    print(f"\n💾 Modelo guardado en: {ruta_modelo}")
    return ruta_modelo

def plot_matriz_confusion(y_real, y_pred, clases, directorio_salida):
    """Genera y guarda la matriz de confusión."""
    plt.figure(figsize=(10, 8))
    matriz = confusion_matrix(y_real, y_pred)
    sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues', 
                xticklabels=clases, yticklabels=clases)
    plt.title('Matriz de Confusión')
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Etiqueta Predicha')
    
    ruta_guardado = directorio_salida / 'matriz_confusion.png'
    plt.savefig(ruta_guardado, bbox_inches='tight')
    plt.close()
    return ruta_guardado

def plot_curva_roc(y_real, y_prob, clases, directorio_salida):
    """Genera y guarda la curva ROC."""
    plt.figure(figsize=(10, 8))
    
    if len(clases) == 2:
        fpr, tpr, _ = roc_curve(y_real, y_prob[:, 1])
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC (AUC = {roc_auc:.2f})')
    else:
        # Para múltiples clases
        y_bin = label_binarize(y_real, classes=range(len(clases)))
        for i in range(len(clases)):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, 
                    label=f'Clase {clases[i]} (AUC = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de Falsos Positivos')
    plt.ylabel('Tasa de Verdaderos Positivos')
    plt.title('Curva ROC')
    plt.legend(loc="lower right")
    
    ruta_guardado = directorio_salida / 'curva_roc.png'
    plt.savefig(ruta_guardado, bbox_inches='tight')
    plt.close()
    return ruta_guardado

def plot_importancia_caracteristicas(modelo, caracteristicas, directorio_salida):
    """Grafica la importancia de las características."""
    try:
        # Obtener el clasificador del pipeline
        if hasattr(modelo, 'named_steps'):
            clasificador = modelo.named_steps['clasificador']
            preprocesador = modelo.named_steps['preprocesador']
            
            # Obtener nombres de características después del preprocesamiento
            nombres_caracteristicas = []
            
            # Para características numéricas
            if 'num' in preprocesador.named_transformers_:
                nombres_caracteristicas.extend(
                    [f"num_{name}" for name in 
                     preprocesador.named_transformers_['num'].get_feature_names_out()]
                )
            
            # Para características categóricas
            if 'cat' in preprocesador.named_transformers_:
                nombres_caracteristicas.extend(
                    preprocesador.named_transformers_['cat'].get_feature_names_out(
                        input_features=caracteristicas
                    )
                )
            
            # Obtener importancia de características
            if hasattr(clasificador, 'feature_importances_'):
                importancias = clasificador.feature_importances_
                
                # Ordenar por importancia
                indices = np.argsort(importancias)[::-1]
                nombres_ordenados = [nombres_caracteristicas[i] for i in indices]
                
                # Graficar
                plt.figure(figsize=(12, 8))
                plt.title("Importancia de las Características")
                plt.barh(range(len(indices)), importancias[indices], align='center')
                plt.yticks(range(len(indices)), [nombres_ordenados[i] for i in range(len(indices))])
                plt.xlabel('Importancia')
                plt.tight_layout()
                
                ruta_guardado = directorio_salida / 'importancia_caracteristicas.png'
                plt.savefig(ruta_guardado, bbox_inches='tight')
                plt.close()
                return ruta_guardado
    except Exception as e:
        print(f"⚠️ Error al graficar importancia de características: {str(e)}")
        return None

def plot_distribucion_predicciones(y_real, y_pred, directorio_salida):
    """Grafica la distribución de las predicciones vs valores reales."""
    plt.figure(figsize=(10, 6))
    
    # Contar ocurrencias
    conteo_real = pd.Series(y_real).value_counts().sort_index()
    conteo_pred = pd.Series(y_pred).value_counts().sort_index()
    
    # Crear DataFrame para el gráfico
    df_plot = pd.DataFrame({
        'Real': conteo_real,
        'Predicción': conteo_pred
    })
    
    # Graficar
    df_plot.plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Distribución de Clases: Real vs Predicción')
    plt.xlabel('Clase')
    plt.ylabel('Cantidad de Muestras')
    plt.xticks(rotation=0)
    plt.legend()
    
    ruta_guardado = directorio_salida / 'distribucion_predicciones.png'
    plt.savefig(ruta_guardado, bbox_inches='tight')
    plt.close()
    return ruta_guardado

def entrenar_modelo(X, y, caracteristicas, directorio_salida):
    """Entrena el modelo y genera visualizaciones."""
    print("\n🚀 Iniciando entrenamiento del modelo...")
    
    # 1. Identificar tipos de características
    caracteristicas_numericas = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    caracteristicas_categoricas = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"\n📊 Tipos de características:")
    print(f"- Numéricas ({len(caracteristicas_numericas)}): {', '.join(caracteristicas_numericas)}")
    print(f"- Categóricas ({len(caracteristicas_categoricas)}): {', '.join(caracteristicas_categoricas)}")
    
    # 2. Dividir los datos
    print("\n🔀 Dividiendo los datos en conjuntos de entrenamiento (80%) y prueba (20%)...")
    X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"- Tamaño del conjunto de entrenamiento: {len(X_entrenamiento):,} registros")
    print(f"- Tamaño del conjunto de prueba: {len(X_prueba):,} registros")
    
    # 3. Construir y entrenar el modelo
    print("\n🤖 Entrenando el modelo Random Forest...")
    modelo = construir_modelo(caracteristicas_numericas, caracteristicas_categoricas)
    modelo.fit(X_entrenamiento, y_entrenamiento)
    
    # 4. Hacer predicciones
    print("\n🔮 Realizando predicciones...")
    y_prediccion = modelo.predict(X_prueba)
    y_probabilidad = modelo.predict_proba(X_prueba)
    
    # 5. Calcular métricas
    print("\n📈 Calculando métricas de rendimiento...")
    etiquetas_clases = ['Sin Retraso', 'Con Retraso']
    metricas = calcular_metricas(y_prueba, y_prediccion, y_probabilidad, etiquetas_clases)
    
    # 6. Crear directorio para las visualizaciones
    directorio_visualizaciones = directorio_salida / 'metricas'
    directorio_visualizaciones.mkdir(parents=True, exist_ok=True)
    
    # 7. Generar visualizaciones
    print("\n🎨 Generando visualizaciones...")
    rutas_visualizaciones = {
        'matriz_confusion': plot_matriz_confusion(
            y_prueba, y_prediccion, etiquetas_clases, directorio_visualizaciones
        ),
        'curva_roc': plot_curva_roc(
            y_prueba, y_probabilidad, etiquetas_clases, directorio_visualizaciones
        ),
        'importancia_caracteristicas': plot_importancia_caracteristicas(
            modelo, caracteristicas, directorio_visualizaciones
        ),
        'distribucion_predicciones': plot_distribucion_predicciones(
            y_prueba, y_prediccion, directorio_visualizaciones
        )
    }
    
    # 8. Preparar métricas para guardar
    metricas_guardar = {
        'fecha_entrenamiento': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'tamano_entrenamiento': len(X_entrenamiento),
        'tamano_prueba': len(X_prueba),
        'exactitud': metricas['exactitud'],
        'precision': metricas['precision'],
        'recall': metricas['recall'],
        'f1': metricas['f1'],
        'roc_auc': metricas['roc_auc'],
        'reporte': metricas['reporte'],
        'matriz_confusion': metricas['matriz_confusion'],
        'caracteristicas': {
            'todas': caracteristicas,
            'numericas': caracteristicas_numericas,
            'categoricas': caracteristicas_categoricas
        },
        'rutas_visualizaciones': {
            k: str(v) for k, v in rutas_visualizaciones.items() if v is not None
        }
    }
    
    # 9. Guardar métricas
    ruta_metricas = guardar_metricas(metricas_guardar, directorio_visualizaciones)
    
    return modelo, metricas_guardar

def generar_reporte_entrenamiento(metricas, ruta_guardado):
    """Genera un reporte de entrenamiento en formato de texto."""
    contenido = "="*70 + "\n"
    contenido += "REPORTE DE ENTRENAMIENTO - MODELO DE PREDICCIÓN DE RETRASOS DE VUELOS\n"
    contenido += "="*70 + "\n\n"
    
    # Información general
    contenido += "INFORMACIÓN GENERAL\n"
    contenido += "-"*50 + "\n"
    contenido += f"Fecha de generación: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    contenido += f"Tamaño del conjunto de entrenamiento: {metricas['tamano_entrenamiento']:,} registros\n"
    contenido += f"Tamaño del conjunto de prueba: {metricas['tamano_prueba']:,} registros\n"
    contenido += f"Número de características: {len(metricas['caracteristicas']['todas'])}\n\n"
    
    # Métricas de rendimiento
    contenido += "MÉTRICAS DE RENDIMIENTO\n"
    contenido += "-"*50 + "\n"
    contenido += f"Exactitud (Accuracy): {metricas['exactitud']:.4f}\n"
    contenido += f"Precisión (Precision): {metricas['precision']:.4f}\n"
    contenido += f"Sensibilidad (Recall): {metricas['recall']:.4f}\n"
    contenido += f"Puntuación F1: {metricas['f1']:.4f}\n"
    contenido += f"ROC AUC: {metricas['roc_auc']:.4f}\n\n"
    
    # Reporte de clasificación
    contenido += "REPORTE DE CLASIFICACIÓN\n"
    contenido += "-"*50 + "\n"
    for clase in metricas['reporte']:
        if clase in ['0', '1']:  # Para clases 0 y 1
            contenido += f"\nClase {clase} - {'Sin Retraso' if clase == '0' else 'Con Retraso'}:\n"
            clase_data = metricas['reporte'][clase]
            if isinstance(clase_data, dict):
                for metrica, valor in clase_data.items():
                    if metrica != 'support' or (metrica == 'support' and clase in ['0', '1']):
                        contenido += f"  {metrica}: {valor:.4f}\n"
            else:
                contenido += f"  Valor: {clase_data:.4f}\n"
        elif clase in ['accuracy', 'macro avg', 'weighted avg']:
            contenido += f"\n{clase.title()}:\n"
            clase_data = metricas['reporte'][clase]
            if isinstance(clase_data, dict):
                for metrica, valor in clase_data.items():
                    contenido += f"  {metrica}: {valor:.4f}\n"
            else:
                contenido += f"  Valor: {clase_data:.4f}\n"
    
    # Guardar el reporte
    with open(ruta_guardado, 'w', encoding='utf-8') as f:
        f.write(contenido)
    
    print(f"📝 Reporte de entrenamiento guardado en: {ruta_guardado}")
    return ruta_guardado

def main():
    # Configurar rutas
    directorio_base = Path(__file__).parent.parent.parent
    ruta_datos = directorio_base / 'data' / 'processed' / 'flights_clean.parquet'
    directorio_salida = directorio_base / 'models'
    directorio_metricas = directorio_salida / 'metricas'
    
    try:
        print("="*70)
        print("🚀 ENTRENAMIENTO DEL MODELO DE PREDICCIÓN DE RETRASOS DE VUELOS")
        print("="*70)
        
        # 1. Cargar datos
        print("\n[PASO 1/4] 📂 Cargando datos procesados...")
        df = cargar_datos(ruta_datos)
        
        # 2. Preparar características
        print("\n[PASO 2/4] 🛠️  Preparando características...")
        X, y, caracteristicas = preparar_caracteristicas(df)
        
        # 3. Entrenar modelo y generar visualizaciones
        print("\n[PASO 3/4] 🤖 Entrenando el modelo...")
        modelo, metricas = entrenar_modelo(X, y, caracteristicas, directorio_salida)
        
        # 4. Guardar modelo
        print("\n[PASO 4/4] 💾 Guardando el modelo...")
        ruta_modelo = guardar_modelo(modelo, directorio_salida)
        
        # 5. Generar reporte de entrenamiento
        ruta_reporte = directorio_metricas / 'reporte_entrenamiento.txt'
        generar_reporte_entrenamiento(metricas, ruta_reporte)
        
        # Mostrar resumen
        print("\n" + "="*70)
        print("✅ ENTRENAMIENTO COMPLETADO CON ÉXITO")
        print("="*70)
        
        print(f"\n📊 Resumen de métricas:")
        print(f"- Exactitud: {metricas['exactitud']:.4f}")
        print(f"- Precisión: {metricas['precision']:.4f}")
        print(f"- Recall: {metricas['recall']:.4f}")
        print(f"- F1-Score: {metricas['f1']:.4f}")
        print(f"- ROC AUC: {metricas['roc_auc']:.4f}")
        
        print(f"\n📂 Archivos generados:")
        print(f"- Modelo: {ruta_modelo}")
        print(f"- Métricas: {directorio_metricas / 'metricas.json'}")
        print(f"- Reporte: {directorio_metricas / 'reporte_entrenamiento.txt'}")
        print(f"- Visualizaciones guardadas en: {directorio_metricas}")
        
        return 0
        
    except Exception as e:
        print("\n" + "!"*70)
        print("❌ ERROR DURANTE EL ENTRENAMIENTO")
        print("!"*70)
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
