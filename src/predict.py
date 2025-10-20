import mlflow
import pandas as pd
import mlflow.pyfunc

def load_model_from_registry(model_name, stage="Production"):
    """Carga un modelo desde el Model Registry por stage"""
    
    mlflow.set_tracking_uri("http://mlflow:8080")
    
    # Cargar modelo por stage
    model_uri = f"models:/{model_name}/{stage}"
    model = mlflow.pyfunc.load_model(model_uri)
    
    return model

def load_model_by_version(model_name, version):
    """Carga un modelo desde el Model Registry por versión específica"""
    
    mlflow.set_tracking_uri("http://mlflow:8080")
    
    # Cargar modelo por versión
    model_uri = f"models:/{model_name}/{version}"
    model = mlflow.pyfunc.load_model(model_uri)
    
    return model

def main():
    model_name = "wine-quality-classifier"
    
    print("="*60)
    print("🍷 PREDICCIÓN CON MODELOS DE MLFLOW")
    print("="*60)
    
    # OPCIÓN 1: Cargar modelo en Production
    print("\n1️⃣ Cargando modelo desde PRODUCTION...")
    model_prod = load_model_from_registry(model_name, stage="Production")
    print("   ✅ Modelo de Production cargado")
    
    # OPCIÓN 2: Cargar modelo por versión específica
    print("\n2️⃣ Cargando modelo Version 2...")
    model_v2 = load_model_by_version(model_name, version="2")
    print("   ✅ Modelo Version 2 cargado")
    
    # Datos de ejemplo para predicción
    print("\n" + "="*60)
    print("🧪 HACIENDO PREDICCIONES")
    print("="*60)
    
    # Crear datos de prueba
    test_data = pd.DataFrame({
        'alcohol': [12.5, 9.8, 14.2, 10.5],
        'acidity': [3.2, 2.9, 3.8, 3.1],
        'sugar': [8.5, 5.2, 12.0, 6.8]
    })
    
    print("\n📊 Datos de entrada:")
    print(test_data)
    

    
    # Predicciones con modelo en Production
    print("\n🟢 Predicciones con modelo PRODUCTION:")
    predictions_prod = model_prod.predict(test_data)
    print(predictions_prod)

    # Predicciones con Version 2
    print("\n⚪ Predicciones con modelo VERSION 2:")
    predictions_v2 = model_v2.predict(test_data)
    print(predictions_v2)

    # AHORA agregar columnas al DataFrame
    test_data['prediction_production'] = predictions_prod
    test_data['prediction_v2'] = predictions_v2

    # Comparar resultados
    print("\n" + "="*60)
    print("📊 COMPARACIÓN DE PREDICCIONES")
    print("="*60)
    print(test_data)
    
    # Ejemplo de uso en "producción"
    print("\n" + "="*60)
    print("🎯 EJEMPLO: Predecir calidad de un vino nuevo")
    print("="*60)
    
    new_wine = pd.DataFrame({
        'alcohol': [13.0],
        'acidity': [3.5],
        'sugar': [9.0]
    })
    
    prediction = model_prod.predict(new_wine)[0]
    
    quality_map = {
        'bad': '❌ Mala calidad',
        'medium': '🟡 Calidad media',
        'good': '✅ Buena calidad'
    }
    
    print(f"\n🍷 Vino con:")
    print(f"   - Alcohol: {new_wine['alcohol'][0]}%")
    print(f"   - Acidez: {new_wine['acidity'][0]}")
    print(f"   - Azúcar: {new_wine['sugar'][0]} g/L")
    print(f"\n🎯 Predicción: {quality_map.get(prediction, prediction)}")

if __name__ == "__main__":
    main()