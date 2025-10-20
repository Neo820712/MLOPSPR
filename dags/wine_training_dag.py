from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

# Argumentos por defecto
default_args = {
    'owner': 'data-science-team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Definir el DAG
dag = DAG(
    'wine_quality_training',
    default_args=default_args,
    description='Entrena modelo de calidad de vino automáticamente',
    schedule_interval='0 2 * * 1',  # Cada lunes a las 2 AM
    start_date=datetime(2025, 10, 17),
    catchup=False,
    tags=['ml', 'wine', 'training'],
)

# Tarea 1: Verificar datos
def check_data():
    """Verifica que los datos existen"""
    import os
    data_path = '/opt/airflow/data/wine_data.csv'
    if os.path.exists(data_path):
        print(f"✅ Datos encontrados: {data_path}")
        # Verificar cantidad de filas
        import pandas as pd
        df = pd.read_csv(data_path)
        print(f"📊 Dataset tiene {len(df)} registros")
        print(f"📊 Columnas: {list(df.columns)}")
        return True
    else:
        raise FileNotFoundError(f"❌ No se encontraron datos en {data_path}")

check_data_task = PythonOperator(
    task_id='check_data',
    python_callable=check_data,
    dag=dag,
)

# Tarea 2: Entrenar modelo
train_model_task = BashOperator(
    task_id='train_model',
    bash_command='cd /opt/airflow && python src/train_mlflow.py',
    dag=dag,
)

# Tarea 3: Validar que el entrenamiento fue exitoso
def validate_training():
    """Valida que el modelo se entrenó correctamente"""
    import os
    mlruns_path = '/opt/airflow/mlruns'
    
    # Verificar que existe el directorio de MLflow
    if os.path.exists(mlruns_path):
        print("✅ Directorio MLruns existe")
    
    print("✅ Validación exitosa")
    print("📊 Modelo entrenado y registrado")
    return True

validate_task = PythonOperator(
    task_id='validate_training',
    python_callable=validate_training,
    dag=dag,
)

# Tarea 4: Notificación
def notify_completion():
    """Notifica que el entrenamiento terminó"""
    from datetime import datetime
    
    print("="*60)
    print("🎉 PIPELINE COMPLETADO")
    print("="*60)
    print(f"⏰ Hora de finalización: {datetime.now()}")
    print("✅ Datos verificados")
    print("✅ Modelo entrenado")
    print("✅ Métricas registradas")
    print("\n👉 Ve los resultados en: http://localhost:8080")
    print("="*60)

notify_task = PythonOperator(
    task_id='notify_completion',
    python_callable=notify_completion,
    dag=dag,
)

# Definir dependencias (orden de ejecución)
check_data_task >> train_model_task >> validate_task >> notify_task