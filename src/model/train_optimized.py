"""
Entrenamiento optimizado del modelo de predicción de retrasos de vuelos.

Este módulo contiene un pipeline de entrenamiento optimizado para alcanzar 80% de precisión
con uso eficiente de memoria.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder, label_binarize, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import dump, load
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo para las gráficas
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.bbox'] = 'tight'

def cargar_datos_optimizado(ruta_datos, sample_size=200000):
    """Carga los datos de manera optimizada para memoria."""
    print(f"🔍 Cargando datos desde {ruta_datos}...")
    
    # Cargar datos con chunks para optimizar memoria
    chunks = []
    chunk_size = 100000
    
    try:
        # Leer el archivo completo pero con optimización de tipos
        df = pd.read_parquet(ruta_datos)
        
        # Optimizar tipos de datos para reducir memoria
        for col in df.columns:
            if df[col].dtype == 'int64':
                df[col] = pd.to_numeric(df[col], downcast='integer')
            elif df[col].dtype == 'float64':
                df[col] = pd.to_numeric(df[col], downcast='float')
            elif df[col].dtype == 'object':
                df[col] = df[col].astype('category')
        
        # Tomar muestra estratificada
        if len(df) > sample_size:
            print(f"🔄 Tomando muestra estratificada de {sample_size:,} registros...")
            df = df.sample(n=sample_size, random_state=42)
        
        print(f"✅ Datos cargados: {len(df):,} registros")
        return df
        
    except Exception as e:
        print(f"❌ Error al cargar datos: {e}")
        raise

def feature_engineering_avanzado(df):
    """Aplica feature engineering avanzado para mejorar el rendimiento."""
    print("\n🔧 Aplicando feature engineering avanzado...")
    
    # Hacer una copia
    df = df.copy()
    
    # 1. Características temporales mejoradas
    df['DEP_HOUR'] = (df['CRS_DEP_TIME'] // 100).astype(int)
    df['ARR_HOUR'] = (df['CRS_ARR_TIME'] // 100).astype(int)
    
    # 2. Características cíclicas para tiempo
    df['DEP_HOUR_SIN'] = np.sin(2 * np.pi * df['DEP_HOUR']/24)
    df['DEP_HOUR_COS'] = np.cos(2 * np.pi * df['DEP_HOUR']/24)
    df['MONTH_SIN'] = np.sin(2 * np.pi * df['MONTH']/12)
    df['MONTH_COS'] = np.cos(2 * np.pi * df['MONTH']/12)
    df['DAY_OF_WEEK_SIN'] = np.sin(2 * np.pi * df['DAY_OF_WEEK']/7)
    df['DAY_OF_WEEK_COS'] = np.cos(2 * np.pi * df['DAY_OF_WEEK']/7)
    
    # 3. Características de fin de semana y festivos
    df['IS_WEEKEND'] = df['DAY_OF_WEEK'].isin([6, 7]).astype(int)
    df['IS_FRIDAY'] = (df['DAY_OF_WEEK'] == 5).astype(int)
    
    # 4. Características de distancia y tiempo
    df['DISTANCE_CATEGORY'] = pd.cut(df['DISTANCE'], 
                                    bins=[0, 500, 1000, 2000, 5000, np.inf],
                                    labels=['Corta', 'Media', 'Larga', 'Muy Larga', 'Ultra Larga'])
    
    # 5. Características de hora del día
    df['TIME_OF_DAY'] = pd.cut(df['DEP_HOUR'],
                               bins=[0, 6, 12, 18, 24],
                               labels=['Madrugada', 'Mañana', 'Tarde', 'Noche'])
    
    # 6. Características de temporada
    df['SEASON'] = pd.cut(df['MONTH'],
                          bins=[0, 3, 6, 9, 12],
                          labels=['Invierno', 'Primavera', 'Verano', 'Otoño'])
    
    # 7. Interacciones importantes
    df['HOUR_DISTANCE_INTERACTION'] = df['DEP_HOUR'] * np.log1p(df['DISTANCE'])
    df['WEEKEND_DISTANCE_INTERACTION'] = df['IS_WEEKEND'] * df['DISTANCE']
    
    # 8. Características de aerolínea (top carriers)
    top_carriers = df['OP_UNIQUE_CARRIER'].value_counts().nlargest(10).index
    df['CARRIER_CATEGORY'] = df['OP_UNIQUE_CARRIER'].apply(
        lambda x: x if x in top_carriers else 'OTHER'
    )
    
    # 9. Características de aeropuertos (top airports)
    top_origins = df['ORIGIN'].value_counts().nlargest(20).index
    df['ORIGIN_CATEGORY'] = df['ORIGIN'].apply(
        lambda x: x if x in top_origins else 'OTHER'
    )
    
    top_dests = df['DEST'].value_counts().nlargest(20).index
    df['DEST_CATEGORY'] = df['DEST'].apply(
        lambda x: x if x in top_dests else 'OTHER'
    )
    
    # 10. Características de ruta
    df['ROUTE_POPULARITY'] = df.groupby(['ORIGIN', 'DEST'])['OP_UNIQUE_CARRIER'].transform('count')
    df['ROUTE_POPULARITY_CATEGORY'] = pd.cut(df['ROUTE_POPULARITY'],
                                           bins=[0, 10, 50, 200, np.inf],
                                           labels=['Poco Usada', 'Normal', 'Popular', 'Muy Popular'])
    
    print(f"✅ Feature engineering completado. Columnas creadas: {len(df.columns)}")
    return df

def preparar_caracteristicas_optimizadas(df):
    """Prepara las características optimizadas para el modelo."""
    print("\n📊 Preparando características optimizadas...")
    
    # 1. Definir la variable objetivo
    objetivo = 'DEP_DEL15'
    
    # 2. Seleccionar características optimizadas
    caracteristicas = [
        # Características temporales básicas
        'MONTH', 'DAY_OF_WEEK', 'DAY_OF_MONTH',
        # Características cíclicas
        'DEP_HOUR_SIN', 'DEP_HOUR_COS', 'MONTH_SIN', 'MONTH_COS',
        'DAY_OF_WEEK_SIN', 'DAY_OF_WEEK_COS',
        # Características de tiempo
        'DEP_HOUR', 'ARR_HOUR',
        # Características de día/semana
        'IS_WEEKEND', 'IS_FRIDAY',
        # Características de distancia
        'DISTANCE',
        # Interacciones
        'HOUR_DISTANCE_INTERACTION', 'WEEKEND_DISTANCE_INTERACTION',
        # Características categóricas optimizadas
        'CARRIER_CATEGORY', 'TIME_OF_DAY', 'SEASON',
        'DISTANCE_CATEGORY', 'ROUTE_POPULARITY_CATEGORY'
    ]
    
    # 3. Filtrar solo las columnas existentes
    caracteristicas = [f for f in caracteristicas if f in df.columns]
    
    # 4. Seleccionar características y objetivo
    X = df[caracteristicas].copy()
    y = df[objetivo].fillna(0).astype(int)
    
    # 5. Manejar valores faltantes
    for col in X.columns:
        if X[col].dtype in ['object', 'category']:
            if X[col].dtype == 'category':
                X[col] = X[col].cat.add_categories(['MISSING'])
            X[col] = X[col].fillna('MISSING')
        else:
            X[col] = X[col].fillna(X[col].median())
    
    # 6. Optimizar tipos de datos
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = X[col].astype('category')
        elif X[col].dtype in ['int64', 'float64']:
            X[col] = pd.to_numeric(X[col], downcast='integer')
    
    print(f"\n📋 Información del conjunto de datos:")
    print(f"- Total de registros: {len(X):,}")
    print(f"- Porcentaje de vuelos con retraso: {y.mean():.2%}")
    print(f"- Características seleccionadas: {len(caracteristicas)}")
    print(f"- Características numéricas: {len(X.select_dtypes(include=['number']).columns)}")
    print(f"- Características categóricas: {len(X.select_dtypes(include=['category']).columns)}")
    
    return X, y, caracteristicas

def construir_pipeline_optimizado(caracteristicas_numericas, caracteristicas_categoricas):
    """Construye un pipeline optimizado con balanceo de clases y selección de características."""
    print("\n🔧 Construyendo pipeline optimizado...")
    
    # 1. Preprocesamiento para características numéricas
    preprocesador_numerico = Pipeline(steps=[
        ('imputador', SimpleImputer(strategy='median')),
        ('escalador', StandardScaler()),
        ('selector', SelectKBest(f_classif, k='all'))
    ])
    
    # 2. Preprocesamiento para características categóricas
    preprocesador_categorico = Pipeline(steps=[
        ('imputador', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', sparse_output=False, max_categories=50))
    ])
    
    # 3. Combinar preprocesadores
    preprocesador = ColumnTransformer(
        transformers=[
            ('num', preprocesador_numerico, caracteristicas_numericas),
            ('cat', preprocesador_categorico, caracteristicas_categoricas)
        ]
    )
    
    # 4. Pipeline con balanceo de clases
    pipeline = ImbPipeline(steps=[
        ('preprocesador', preprocesador),
        ('smote', SMOTE(random_state=42, sampling_strategy=0.3)),  # Balanceo moderado
        ('clasificador', RandomForestClassifier(
            n_estimators=200,      # Más árboles
            max_depth=15,          # Más profundidad
            min_samples_split=10,   # Más exigente
            min_samples_leaf=5,    # Más exigente
            max_features='sqrt',    # Mejor para Random Forest
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced',
            verbose=0
        ))
    ])
    
    return pipeline

def optimizar_hiperparametros(X, y):
    """Optimiza los hiperparámetros del modelo usando GridSearch."""
    print("\n🔍 Optimizando hiperparámetros...")
    
    # Dividir datos para validación
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Pipeline base
    caracteristicas_numericas = X_train.select_dtypes(include=['number']).columns.tolist()
    caracteristicas_categoricas = X_train.select_dtypes(include=['category']).columns.tolist()
    
    pipeline = construir_pipeline_optimizado(caracteristicas_numericas, caracteristicas_categoricas)
    
    # Grid de hiperparámetros reducido para eficiencia
    param_grid = {
        'clasificador__n_estimators': [100, 200],
        'clasificador__max_depth': [10, 15, 20],
        'clasificador__min_samples_split': [5, 10],
        'clasificador__min_samples_leaf': [2, 5],
        'clasificador__max_features': ['sqrt', 'log2']
    }
    
    # GridSearch con validación cruzada
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    print("🔍 Buscando mejores hiperparámetros...")
    grid_search.fit(X_train, y_train)
    
    print(f"✅ Mejores hiperparámetros: {grid_search.best_params_}")
    print(f"📊 Mejor score de validación: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

def entrenar_modelo_optimizado(X, y, caracteristicas, directorio_salida):
    """Entrena el modelo optimizado y genera visualizaciones."""
    print("\n🚀 Iniciando entrenamiento optimizado...")
    
    # 1. Identificar tipos de características
    caracteristicas_numericas = X.select_dtypes(include=['number']).columns.tolist()
    caracteristicas_categoricas = X.select_dtypes(include=['category']).columns.tolist()
    
    print(f"\n📊 Tipos de características:")
    print(f"- Numéricas ({len(caracteristicas_numericas)}): {', '.join(caracteristicas_numericas[:5])}...")
    print(f"- Categóricas ({len(caracteristicas_categoricas)}): {', '.join(caracteristicas_categoricas[:5])}...")
    
    # 2. Dividir los datos
    print("\n🔀 Dividiendo los datos en conjuntos de entrenamiento (80%) y prueba (20%)...")
    X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"- Tamaño del conjunto de entrenamiento: {len(X_entrenamiento):,} registros")
    print(f"- Tamaño del conjunto de prueba: {len(X_prueba):,} registros")
    
    # 3. Optimizar hiperparámetros (con muestra más pequeña para eficiencia)
    if len(X_entrenamiento) > 50000:
        print("🔄 Usando muestra para optimización de hiperparámetros...")
        X_sample = X_entrenamiento.sample(n=50000, random_state=42)
        y_sample = y_entrenamiento.loc[X_sample.index]
        modelo_optimizado = optimizar_hiperparametros(X_sample, y_sample)
    else:
        modelo_optimizado = optimizar_hiperparametros(X_entrenamiento, y_entrenamiento)
    
    # 4. Entrenar con todos los datos
    print("\n🤖 Entrenando modelo final con todos los datos...")
    modelo_optimizado.fit(X_entrenamiento, y_entrenamiento)
    
    # 5. Hacer predicciones
    print("\n🔮 Realizando predicciones...")
    y_prediccion = modelo_optimizado.predict(X_prueba)
    y_probabilidad = modelo_optimizado.predict_proba(X_prueba)
    
    # 6. Calcular métricas
    print("\n📈 Calculando métricas de rendimiento...")
    etiquetas_clases = ['Sin Retraso', 'Con Retraso']
    metricas = calcular_metricas(y_prueba, y_prediccion, y_probabilidad, etiquetas_clases)
    
    # 7. Crear directorio para las visualizaciones
    directorio_visualizaciones = directorio_salida / 'metricas_optimizadas'
    directorio_visualizaciones.mkdir(parents=True, exist_ok=True)
    
    # 8. Generar visualizaciones
    print("\n🎨 Generando visualizaciones...")
    rutas_visualizaciones = {
        'matriz_confusion': plot_matriz_confusion(
            y_prueba, y_prediccion, etiquetas_clases, directorio_visualizaciones
        ),
        'curva_roc': plot_curva_roc(
            y_prueba, y_probabilidad, etiquetas_clases, directorio_visualizaciones
        ),
        'importancia_caracteristicas': plot_importancia_caracteristicas(
            modelo_optimizado, caracteristicas, directorio_visualizaciones
        ),
        'distribucion_predicciones': plot_distribucion_predicciones(
            y_prueba, y_prediccion, directorio_visualizaciones
        )
    }
    
    # 9. Preparar métricas para guardar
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
    
    # 10. Guardar métricas
    ruta_metricas = guardar_metricas(metricas_guardar, directorio_visualizaciones, 'metricas_optimizadas.json')
    
    return modelo_optimizado, metricas_guardar

# Funciones de visualización (reutilizadas del script anterior)
def calcular_metricas(y_real, y_pred, y_prob, etiquetas_clases):
    """Calcula y devuelve un diccionario con varias métricas de evaluación."""
    exactitud = accuracy_score(y_real, y_pred)
    precision = precision_score(y_real, y_pred, average='weighted')
    recall = recall_score(y_real, y_pred, average='weighted')
    f1 = f1_score(y_real, y_pred, average='weighted')
    
    if len(etiquetas_clases) == 2:
        roc_auc = roc_auc_score(y_real, y_prob[:, 1])
    else:
        roc_auc = roc_auc_score(y_real, y_prob, multi_class='ovr')
    
    reporte = classification_report(y_real, y_pred, target_names=etiquetas_clases, output_dict=True)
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
    
    with open(ruta_metricas, 'w') as f:
        json.dump(metricas, f, indent=4)
    
    print(f"\n📊 Métricas guardadas en: {ruta_metricas}")
    return ruta_metricas

def guardar_modelo(modelo, directorio_salida, nombre_archivo='modelo_retraso_vuelos_optimizado.joblib'):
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
    plt.title('Matriz de Confusión - Modelo Optimizado')
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Etiqueta Predicha')
    
    ruta_guardado = directorio_salida / 'matriz_confusion_optimizada.png'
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
    
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de Falsos Positivos')
    plt.ylabel('Tasa de Verdaderos Positivos')
    plt.title('Curva ROC - Modelo Optimizado')
    plt.legend(loc="lower right")
    
    ruta_guardado = directorio_salida / 'curva_roc_optimizada.png'
    plt.savefig(ruta_guardado, bbox_inches='tight')
    plt.close()
    return ruta_guardado

def plot_importancia_caracteristicas(modelo, caracteristicas, directorio_salida):
    """Grafica la importancia de las características."""
    try:
        if hasattr(modelo, 'named_steps'):
            clasificador = modelo.named_steps['clasificador']
            preprocesador = modelo.named_steps['preprocesador']
            
            if hasattr(clasificador, 'feature_importances_'):
                importancias = clasificador.feature_importances_
                
                # Obtener nombres de características
                nombres_caracteristicas = []
                
                # Para características numéricas
                if 'num' in preprocesador.named_transformers_:
                    nombres_caracteristicas.extend(
                        preprocesador.named_transformers_['num'].get_feature_names_out()
                    )
                
                # Para características categóricas
                if 'cat' in preprocesador.named_transformers_:
                    nombres_caracteristicas.extend(
                        preprocesador.named_transformers_['cat'].get_feature_names_out()
                    )
                
                # Ordenar por importancia
                indices = np.argsort(importancias)[::-1][:20]  # Top 20
                nombres_ordenados = [nombres_caracteristicas[i] for i in indices]
                
                # Graficar
                plt.figure(figsize=(12, 8))
                plt.title("Importancia de las Características - Modelo Optimizado")
                plt.barh(range(len(indices)), importancias[indices], align='center')
                plt.yticks(range(len(indices)), [nombres_ordenados[i] for i in range(len(indices))])
                plt.xlabel('Importancia')
                plt.tight_layout()
                
                ruta_guardado = directorio_salida / 'importancia_caracteristicas_optimizada.png'
                plt.savefig(ruta_guardado, bbox_inches='tight')
                plt.close()
                return ruta_guardado
    except Exception as e:
        print(f"⚠️ Error al graficar importancia de características: {str(e)}")
        return None

def plot_distribucion_predicciones(y_real, y_pred, directorio_salida):
    """Grafica la distribución de las predicciones vs valores reales."""
    plt.figure(figsize=(10, 6))
    
    conteo_real = pd.Series(y_real).value_counts().sort_index()
    conteo_pred = pd.Series(y_pred).value_counts().sort_index()
    
    df_plot = pd.DataFrame({
        'Real': conteo_real,
        'Predicción': conteo_pred
    })
    
    df_plot.plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Distribución de Clases: Real vs Predicción - Modelo Optimizado')
    plt.xlabel('Clase')
    plt.ylabel('Cantidad de Muestras')
    plt.xticks(rotation=0)
    plt.legend()
    
    ruta_guardado = directorio_salida / 'distribucion_predicciones_optimizada.png'
    plt.savefig(ruta_guardado, bbox_inches='tight')
    plt.close()
    return ruta_guardado

def generar_reporte_entrenamiento_optimizado(metricas, ruta_guardado):
    """Genera un reporte de entrenamiento optimizado."""
    contenido = "="*70 + "\n"
    contenido += "REPORTE DE ENTRENAMIENTO - MODELO OPTIMIZADO DE PREDICCIÓN DE RETRASOS DE VUELOS\n"
    contenido += "="*70 + "\n\n"
    
    contenido += "INFORMACIÓN GENERAL\n"
    contenido += "-"*50 + "\n"
    contenido += f"Fecha de generación: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    contenido += f"Tamaño del conjunto de entrenamiento: {metricas['tamano_entrenamiento']:,} registros\n"
    contenido += f"Tamaño del conjunto de prueba: {metricas['tamano_prueba']:,} registros\n"
    contenido += f"Número de características: {len(metricas['caracteristicas']['todas'])}\n\n"
    
    contenido += "MÉTRICAS DE RENDIMIENTO\n"
    contenido += "-"*50 + "\n"
    contenido += f"Exactitud (Accuracy): {metricas['exactitud']:.4f}\n"
    contenido += f"Precisión (Precision): {metricas['precision']:.4f}\n"
    contenido += f"Sensibilidad (Recall): {metricas['recall']:.4f}\n"
    contenido += f"Puntuación F1: {metricas['f1']:.4f}\n"
    contenido += f"ROC AUC: {metricas['roc_auc']:.4f}\n\n"
    
    contenido += "REPORTE DE CLASIFICACIÓN\n"
    contenido += "-"*50 + "\n"
    for clase in metricas['reporte']:
        if clase in ['Sin Retraso', 'Con Retraso']:
            contenido += f"\n{clase}:\n"
            clase_data = metricas['reporte'][clase]
            if isinstance(clase_data, dict):
                for metrica, valor in clase_data.items():
                    contenido += f"  {metrica}: {valor:.4f}\n"
        elif clase in ['accuracy', 'macro avg', 'weighted avg']:
            contenido += f"\n{clase.title()}:\n"
            clase_data = metricas['reporte'][clase]
            if isinstance(clase_data, dict):
                for metrica, valor in clase_data.items():
                    contenido += f"  {metrica}: {valor:.4f}\n"
    
    with open(ruta_guardado, 'w', encoding='utf-8') as f:
        f.write(contenido)
    
    print(f"📝 Reporte de entrenamiento guardado en: {ruta_guardado}")
    return ruta_guardado

def main():
    """Función principal del entrenamiento optimizado."""
    # Configurar rutas
    directorio_base = Path(__file__).parent.parent.parent
    ruta_datos = directorio_base / 'data' / 'processed' / 'flights_clean.parquet'
    directorio_salida = directorio_base / 'models'
    directorio_metricas = directorio_salida / 'metricas_optimizadas'
    
    try:
        print("="*70)
        print("🚀 ENTRENAMIENTO OPTIMIZADO DEL MODELO DE PREDICCIÓN DE RETRASOS DE VUELOS")
        print("="*70)
        
        # 1. Cargar datos optimizados
        print("\n[PASO 1/5] 📂 Cargando datos procesados...")
        df = cargar_datos_optimizado(ruta_datos, sample_size=200000)
        
        # 2. Feature engineering avanzado
        print("\n[PASO 2/5] 🔧 Aplicando feature engineering avanzado...")
        df_engineered = feature_engineering_avanzado(df)
        
        # 3. Preparar características optimizadas
        print("\n[PASO 3/5] 🛠️  Preparando características optimizadas...")
        X, y, caracteristicas = preparar_caracteristicas_optimizadas(df_engineered)
        
        # 4. Entrenar modelo optimizado
        print("\n[PASO 4/5] 🤖 Entrenando modelo optimizado...")
        modelo, metricas = entrenar_modelo_optimizado(X, y, caracteristicas, directorio_salida)
        
        # 5. Guardar modelo y generar reporte
        print("\n[PASO 5/5] 💾 Guardando modelo y generando reporte...")
        ruta_modelo = guardar_modelo(modelo, directorio_salida)
        ruta_reporte = directorio_metricas / 'reporte_entrenamiento_optimizado.txt'
        generar_reporte_entrenamiento_optimizado(metricas, ruta_reporte)
        
        # Mostrar resumen
        print("\n" + "="*70)
        print("✅ ENTRENAMIENTO OPTIMIZADO COMPLETADO CON ÉXITO")
        print("="*70)
        
        print(f"\n📊 Resumen de métricas:")
        print(f"- Exactitud: {metricas['exactitud']:.4f}")
        print(f"- Precisión: {metricas['precision']:.4f}")
        print(f"- Recall: {metricas['recall']:.4f}")
        print(f"- F1-Score: {metricas['f1']:.4f}")
        print(f"- ROC AUC: {metricas['roc_auc']:.4f}")
        
        # Verificar si alcanzamos el objetivo del 80%
        if metricas['exactitud'] >= 0.80:
            print(f"\n🎉 ¡OBJETIVO ALCANZADO! Exactitud del {metricas['exactitud']:.2%}")
        else:
            print(f"\n📈 Objetivo no alcanzado. Exactitud actual: {metricas['exactitud']:.2%}")
            print("💡 Se recomienda ajustar hiperparámetros o probar otros algoritmos")
        
        print(f"\n📂 Archivos generados:")
        print(f"- Modelo: {ruta_modelo}")
        print(f"- Métricas: {directorio_metricas / 'metricas_optimizadas.json'}")
        print(f"- Reporte: {directorio_metricas / 'reporte_entrenamiento_optimizado.txt'}")
        print(f"- Visualizaciones guardadas en: {directorio_metricas}")
        
        return 0
        
    except Exception as e:
        print("\n" + "!"*70)
        print("❌ ERROR DURANTE EL ENTRENAMIENTO OPTIMIZADO")
        print("!"*70)
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
