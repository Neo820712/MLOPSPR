from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    'owner': 'data-science-team',
    'depends_on_past': False,
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'wine_quality_validation',
    default_args=default_args,
    description='Valida el modelo en producción cada hora',
    schedule_interval='@hourly',  # ← Cada hora
    start_date=datetime(2025, 10, 17),
    catchup=False,
    tags=['ml', 'validation', 'monitoring'],
)

def check_model_performance():
    """Verifica la performance del modelo"""
    import mlflow
    import os
    
    # Configurar MLflow
    mlflow.set_tracking_uri("http://mlflow:8080")
    
    print("="*60)
    print("🔍 VALIDACIÓN DE MODELO EN PRODUCCIÓN")
    print("="*60)
    
    # Buscar último run
    runs = mlflow.search_runs(
        experiment_names=['wine-quality-classifier'],
        order_by=['start_time DESC'],
        max_results=1
    )
    
    if len(runs) > 0:
        latest_run = runs.iloc[0]
        test_accuracy = latest_run['metrics.test_accuracy']
        
        print(f"📊 Último modelo:")
        print(f"   Run ID: {latest_run['run_id'][:8]}")
        print(f"   Test Accuracy: {test_accuracy:.2%}")
        
        # Verificar threshold
        if test_accuracy < 0.45:  # 45% threshold
            print("⚠️ WARNING: Accuracy por debajo del threshold!")
            print("   Se requiere reentrenamiento")
            return False
        else:
            print("✅ Modelo dentro del threshold esperado")
            return True
    else:
        print("❌ No se encontraron runs")
        return False

validation_task = PythonOperator(
    task_id='validate_model',
    python_callable=check_model_performance,
    dag=dag,
)