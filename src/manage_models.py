import mlflow
from mlflow.tracking import MlflowClient

def main():
    # Conectar a MLflow
    mlflow.set_tracking_uri("http://mlflow:8080")
    client = MlflowClient()
    
    model_name = "wine-quality-classifier"
    
    print("🔍 Modelos disponibles:")
    print("="*60)
    
    # Listar todas las versiones
    versions = client.search_model_versions(f"name='{model_name}'")
    
    for version in versions:
        print(f"Version {version.version}: Stage = {version.current_stage}")
    
    print("\n" + "="*60)
    print("🎯 Gestionando etapas del modelo...")
    print("="*60)
    
    # Supongamos que Version 3 fue la mejor (51.50% accuracy)
    best_version = "3"
    
    # 1. Promover Version 3 a Staging (para pruebas)
    print(f"\n1️⃣ Promoviendo Version {best_version} a STAGING...")
    client.transition_model_version_stage(
        name=model_name,
        version=best_version,
        stage="Staging"
    )
    print(f"   ✅ Version {best_version} está ahora en STAGING")
    
    # 2. Después de probar, promover a Production
    print(f"\n2️⃣ Promoviendo Version {best_version} a PRODUCTION...")
    client.transition_model_version_stage(
        name=model_name,
        version=best_version,
        stage="Production"
    )
    print(f"   ✅ Version {best_version} está ahora en PRODUCTION")
    
    # 3. Archivar una versión vieja (Version 1)
    print(f"\n3️⃣ Archivando Version 1...")
    client.transition_model_version_stage(
        name=model_name,
        version="1",
        stage="Archived"
    )
    print(f"   ✅ Version 1 está ahora ARCHIVED")
    
    # 4. Mostrar estado final
    print("\n" + "="*60)
    print("📊 ESTADO FINAL DE VERSIONES:")
    print("="*60)
    
    versions = client.search_model_versions(f"name='{model_name}'")
    for version in sorted(versions, key=lambda x: int(x.version)):
        emoji = {
            "Production": "🟢",
            "Staging": "🟡",
            "Archived": "📦",
            "None": "⚪"
        }
        stage_emoji = emoji.get(version.current_stage, "⚪")
        print(f"{stage_emoji} Version {version.version}: {version.current_stage}")
    
    print("\n👉 Ve los cambios en: http://localhost:8080/#/models/wine-quality-classifier")

if __name__ == "__main__":
    main()