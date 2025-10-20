from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

default_args = {
    'owner': 'data-science-team',
    'depends_on_past': False,
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'wine_training_branching',
    default_args=default_args,
    description='Pipeline con branching - diferentes rutas según accuracy',
    schedule_interval=None,
    start_date=datetime(2025, 10, 17),
    catchup=False,
    tags=['ml', 'wine', 'branching', 'conditional'],
)

# Tarea 1: Entrenar modelo
def train_model(**context):
    """Entrena el modelo y retorna métricas"""
    import mlflow
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    import random
    
    print("🎯 Entrenando modelo...")
    
    mlflow.set_tracking_uri("http://mlflow:8080")
    mlflow.set_experiment("wine-quality-classifier")
    
    df = pd.read_csv('/opt/airflow/data/wine_data.csv')
    X = df[['alcohol', 'acidity', 'sugar']]
    y = df['quality']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random.randint(1, 100)
    )
    
    with mlflow.start_run(run_name="branching-training"):
        # Variar parámetros para obtener diferentes accuracies
        C_value = random.choice([0.1, 1.0, 10.0])
        model = LogisticRegression(C=C_value, penalty='l2', solver='liblinear')
        model.fit(X_train, y_train)
        
        test_accuracy = accuracy_score(y_test, model.predict(X_test))
        
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.log_param("C", C_value)
        mlflow.sklearn.log_model(model, "model")
        
        run_id = mlflow.active_run().info.run_id
        
        print(f"✅ Entrenamiento completado!")
        print(f"   Test Accuracy: {test_accuracy:.2%}")
        print(f"   Run ID: {run_id}")
    
    return {
        'run_id': run_id,
        'test_accuracy': test_accuracy,
        'C': C_value
    }

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag,
)

# Tarea 2: Decidir qué camino tomar (BRANCH)
def decide_path(**context):
    """Decide qué ruta seguir basándose en accuracy"""
    
    task_instance = context['task_instance']
    metrics = task_instance.xcom_pull(task_ids='train_model')
    accuracy = metrics['test_accuracy']
    
    print("="*60)
    print("🔀 DECISIÓN DE BRANCHING")
    print("="*60)
    print(f"Test Accuracy: {accuracy:.2%}")
    print()
    
    # Definir thresholds
    if accuracy >= 0.50:
        print("✅ Accuracy >= 50%")
        print("   → Ruta: PRODUCTION")
        decision = 'promote_to_production'
    elif accuracy >= 0.45:
        print("🟡 Accuracy entre 45% y 50%")
        print("   → Ruta: STAGING")
        decision = 'promote_to_staging'
    else:
        print("❌ Accuracy < 45%")
        print("   → Ruta: ALERT (requiere reentrenamiento)")
        decision = 'send_alert'
    
    print("="*60)
    
    return decision  # Retorna el task_id de la siguiente tarea a ejecutar

branch_task = BranchPythonOperator(
    task_id='decide_path',
    python_callable=decide_path,
    dag=dag,
)

# Ruta 1: Promover a Production
def promote_production(**context):
    task_instance = context['task_instance']
    metrics = task_instance.xcom_pull(task_ids='train_model')
    
    print("="*60)
    print("🟢 PROMOCIÓN A PRODUCTION")
    print("="*60)
    print(f"Run ID: {metrics['run_id']}")
    print(f"Accuracy: {metrics['test_accuracy']:.2%}")
    print("🚀 Desplegando a production...")
    print("✅ Modelo ahora disponible en production")
    print("="*60)

production_task = PythonOperator(
    task_id='promote_to_production',
    python_callable=promote_production,
    dag=dag,
)

# Ruta 2: Promover a Staging
def promote_staging(**context):
    task_instance = context['task_instance']
    metrics = task_instance.xcom_pull(task_ids='train_model')
    
    print("="*60)
    print("🟡 PROMOCIÓN A STAGING")
    print("="*60)
    print(f"Run ID: {metrics['run_id']}")
    print(f"Accuracy: {metrics['test_accuracy']:.2%}")
    print("🧪 Desplegando a staging para pruebas...")
    print("✅ Modelo en staging, requiere validación adicional")
    print("="*60)

staging_task = PythonOperator(
    task_id='promote_to_staging',
    python_callable=promote_staging,
    dag=dag,
)

# Ruta 3: Enviar alerta
def send_alert(**context):
    task_instance = context['task_instance']
    metrics = task_instance.xcom_pull(task_ids='train_model')
    
    print("="*60)
    print("🔴 ALERTA: MODELO INSUFICIENTE")
    print("="*60)
    print(f"Run ID: {metrics['run_id']}")
    print(f"Accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Threshold mínimo: 45%")
    print()
    print("⚠️ ACCIONES REQUERIDAS:")
    print("   1. Revisar calidad de datos")
    print("   2. Ajustar hiperparámetros")
    print("   3. Considerar más features")
    print("   4. Programar reentrenamiento")
    print()
    print("📧 Alerta enviada al equipo de ML")
    print("="*60)

alert_task = PythonOperator(
    task_id='send_alert',
    python_callable=send_alert,
    dag=dag,
)

# Tarea de finalización (se ejecuta después de cualquier rama)
join_task = EmptyOperator(
    task_id='pipeline_complete',
    trigger_rule='none_failed_min_one_success',  # Se ejecuta si al menos una rama tuvo éxito
    dag=dag,
)

# Definir el flujo con branching
train_task >> branch_task

# Las 3 posibles rutas
branch_task >> production_task >> join_task
branch_task >> staging_task >> join_task
branch_task >> alert_task >> join_task