import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_and_register_model(params, version_name):
    """Entrena y registra un modelo con parámetros específicos"""
    
    mlflow.set_tracking_uri("http://mlflow:8080")
    mlflow.set_experiment("wine-quality-classifier")
    
    with mlflow.start_run(run_name=version_name) as run:
        
        # Cargar datos
        print(f"\n🎯 Entrenando {version_name}...")
        df = pd.read_csv('data/wine_data.csv')
        
        X = df[['alcohol', 'acidity', 'sugar']]
        y = df['quality']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Registrar parámetros
        mlflow.log_params(params)
        
        # Entrenar
        model = LogisticRegression(**params)
        model.fit(X_train, y_train)
        
        # Evaluar
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        
        mlflow.log_metrics({
            'train_accuracy': train_acc,
            'test_accuracy': test_acc
        })
        
        # Guardar modelo
        mlflow.sklearn.log_model(model, "model")
        
        # Registrar en Model Registry
        model_uri = f"runs:/{run.info.run_id}/model"
        registered_model = mlflow.register_model(
            model_uri=model_uri,
            name="wine-quality-classifier"
        )
        
        print(f"✅ Version {registered_model.version}: "
              f"Train={train_acc:.2%}, Test={test_acc:.2%}")
        
        return registered_model.version, test_acc

def main():
    print("🚀 Entrenando múltiples versiones del modelo...")
    
    # Configuración 1: Regularización débil
    config1 = {
        'penalty': 'l2',
        'C': 0.1,  # Más regularización
        'max_iter': 1000,
        'random_state': 42
    }
    
    # Configuración 2: Sin regularización
    config2 = {
        'penalty': 'l2',
        'C': 10.0,  # Menos regularización
        'max_iter': 1000,
        'random_state': 42
    }
    
    # Configuración 3: L1 regularization
    config3 = {
        'penalty': 'l1',
        'C': 1.0,
        'solver': 'liblinear',  # L1 necesita este solver
        'max_iter': 1000,
        'random_state': 42
    }
    
    # Entrenar las 3 versiones
    results = []
    results.append(train_and_register_model(config1, "model-weak-regularization"))
    results.append(train_and_register_model(config2, "model-strong-regularization"))
    results.append(train_and_register_model(config3, "model-l1-regularization"))
    
    # Mostrar resumen
    print("\n" + "="*60)
    print("📊 RESUMEN DE VERSIONES")
    print("="*60)
    for version, accuracy in results:
        print(f"Version {version}: Test Accuracy = {accuracy:.2%}")
    
    # Encontrar mejor modelo
    best_version = max(results, key=lambda x: x[1])
    print(f"\n🏆 Mejor modelo: Version {best_version[0]} "
          f"con {best_version[1]:.2%} accuracy")
    
    print(f"\n👉 Ve los modelos en: http://localhost:8080/#/models/wine-quality-classifier")

if __name__ == "__main__":
    main()