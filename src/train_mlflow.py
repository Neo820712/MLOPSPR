import os
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def main():
    # --- INICIO DE LA CORRECCIÓN ---
    # Configurar MLflow para que se comunique con el SERVIDOR de MLflow
    # "mlflow" es el nombre del servicio en docker-compose.yml
    # "8080" es el puerto en el que escucha ESE servicio
    tracking_uri = "http://mlflow:8080"
    mlflow.set_tracking_uri(tracking_uri)
    
    # Esta lógica de detección está bien para saber dónde corremos
    if os.path.exists('/opt/airflow'):
        print(f"🔧 Entorno: Airflow (Cliente)")
    else:
        print(f"🔧 Entorno: Local/MLflow (Cliente)")
        
    print(f"📍 MLflow URI (Servidor): {tracking_uri}")
    # --- FIN DE LA CORRECCIÓN ---
    
    # Configurar experimento
    mlflow.set_experiment("wine-quality-classifier")
    
    # Cargar datos (Esta lógica está CORRECTA)
    print("📂 Cargando datos...")
    if os.path.exists('/opt/airflow/data/wine_data.csv'):
        data_path = '/opt/airflow/data/wine_data.csv'
    else:
        data_path = 'data/wine_data.csv'
    
    df = pd.read_csv(data_path)
    
    # Preparar datos
    X = df[['alcohol', 'acidity', 'sugar']]
    y = df['quality']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Entrenar con MLflow
    print("🎯 Entrenando modelo...")
    
    with mlflow.start_run(run_name="model-v1"):
        # Parámetros del modelo
        params = {
            'C': 1.0,
            'penalty': 'l2',
            'solver': 'liblinear',
            'max_iter': 1000
        }
        
        # Log parameters
        mlflow.log_params(params)
        
        # Entrenar modelo
        model = LogisticRegression(**params)
        model.fit(X_train, y_train)
        
        # Predicciones
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Métricas
        train_accuracy = accuracy_score(y_train, y_pred_train)
        test_accuracy = accuracy_score(y_test, y_pred_test)
        
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
        
        # Guardar modelo
        mlflow.sklearn.log_model(model, "model")
        
        print(f"✅ Entrenamiento completado!")
        print(f"   Train Accuracy: {train_accuracy:.2%}")
        print(f"   Test Accuracy: {test_accuracy:.2%}")
        
        # Registrar en Model Registry
        try:
            model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
            registered_model = mlflow.register_model(
                model_uri=model_uri,
                name="wine-quality-classifier"
            )
            print(f"📦 Modelo registrado - Versión: {registered_model.version}")
        except Exception as e:
            print(f"⚠️ No se pudo registrar en Model Registry: {e}")
            print("   (Esto es normal si el backend no soporta registry)")

if __name__ == "__main__":
    main()