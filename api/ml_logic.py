import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
import plotly.express as px
from datetime import datetime # Importar datetime para la marca de tiempo

def train_val_test_split(df, rstate=42, shuffle=True, stratify=None):
    # Función para dividir los datos
    strat = df[stratify] if stratify else None
    train_set, test_set = train_test_split(
        df, test_size=0.4, random_state=rstate, shuffle=shuffle, stratify=strat)
    strat = test_set[stratify] if stratify else None
    val_set, test_set = train_test_split(
        test_set, test_size=0.5, random_state=rstate, shuffle=shuffle, stratify=strat)
    return (train_set, val_set, test_set)

def remove_labels(df, label_name):
    # Función para separar características y etiquetas
    X = df.drop(label_name, axis=1)
    y = df[label_name].copy()
    return X, y

def run_ml_pipeline():
    # Establecer la ruta base. Esto asume que ml_logic.py está en 'api' y 'datasets' está en la raíz.
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(BASE_DIR, 'datasets', 'TotalFeatures-ISCXFlowMeter.csv')

    # Nombre de la columna de etiqueta (CORREGIDO de 'calss' a 'class')
    LABEL_NAME = 'class'

    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        return {'error': f'No se encontró el archivo del dataset: {csv_path}. Asegúrate de que la ruta sea correcta.'}

    # --- Preparación de datos ---
    data_head_html = df.head(10).to_html(classes='table table-striped table-bordered', justify='center')

    # CORREGIDO: Usar LABEL_NAME ('class') en lugar de 'calss'
    try:
        train_set, val_set, test_set = train_val_test_split(df, stratify=LABEL_NAME)
    except KeyError:
        return {'error': f"La columna de etiqueta '{LABEL_NAME}' no se encontró. Verifica el nombre de la columna en tu CSV."}
        
    X_train, y_train = remove_labels(train_set, LABEL_NAME)
    X_val, y_val = remove_labels(val_set, LABEL_NAME)

    # --- Modelo completo ---
    clf_full = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    clf_full.fit(X_train, y_train)

    importances = pd.Series(clf_full.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    # Top 10 características
    top_features = list(importances.head(10).index) 

    # --- Modelo reducido ---
    X_train_red = X_train[top_features]
    X_val_red = X_val[top_features]

    clf_reduced = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    clf_reduced.fit(X_train_red, y_train)

    y_pred = clf_reduced.predict(X_val_red)
    
    # Manejar el error de f1_score si hay un solo tipo de clase
    try:
        f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)
    except ValueError as e:
        print(f"Advertencia de f1_score: {e}. Configurando f1 a 0.")
        f1 = 0.0

    accuracy = accuracy_score(y_val, y_pred)

    # --- Gráfica Plotly ---
    feat_1, feat_2 = top_features[:2]
    plot_df = val_set.sample(n=min(1000, len(val_set)), random_state=42)
    # CORREGIDO: Usar LABEL_NAME ('class')
    fig = px.scatter(plot_df, x=feat_1, y=feat_2, color=LABEL_NAME,
                     title=f'{feat_1} vs {feat_2}')
    plot_html = fig.to_html(full_html=False, include_plotlyjs='cdn')

    # --- Guardar resultados en JSON ---
    # Asume que el JSON se guarda al mismo nivel que 'api'
    results_path = os.path.join(BASE_DIR, 'model_results.json')
    
    results_data = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'f1_score': float(f1),
        'accuracy': float(accuracy),
        'top_features': top_features,
        'data_head_html': data_head_html,
        'plot_html': plot_html
    }

    with open(results_path, 'w') as f:
        json.dump(results_data, f, indent=4)

    print(f"✅ Resultados guardados en: {results_path}")

    return {
        'f1_score': f1,
        'accuracy': accuracy,
        'top_features': top_features,
        'data_head_html': data_head_html,
        'plot_html': plot_html,
        'error': None
    }