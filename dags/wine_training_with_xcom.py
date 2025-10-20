from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

default_args = {
    'owner': 'data-science-team',
    'depends_on_past': False,
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'wine_training_with_decisions',
    default_args=default_args,
    description='Entrena modelo y toma decisiones basadas en métricas - CON PROMOCIÓN REAL',
    schedule_interval=None,
    start_date=datetime(2025, 10, 17),
    catchup=False,
    tags=['ml', 'wine', 'xcom', 'decisions'],
)

def train_and_evaluate(**context):
    """Entrena el modelo y retorna las métricas"""
    import mlflow
    import mlflow.sklearn
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    
    print("🎯 Entrenando modelo...")
    
    mlflow.set_tracking_uri("http://mlflow:8080")
    mlflow.set_experiment("wine-quality-classifier")
    
    df = pd.read_csv('/opt/airflow/data/wine_data.csv')
    X = df[['alcohol', 'acidity', 'sugar']]
    y = df['quality']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    with mlflow.start_run(run_name="xcom-training-real"):
        params = {
            'C': 1.0,
            'penalty': 'l2',
            'solver': 'liblinear',
            'max_iter': 1000
        }
        
        mlflow.log_params(params)
        
        model = LogisticRegression(**params)
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        train_accuracy = accuracy_score(y_train, y_pred_train)
        test_accuracy = accuracy_score(y_test, y_pred_test)
        
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.sklearn.log_model(model, "model")
        
        run_id = mlflow.active_run().info.run_id
        
        print(f"✅ Entrenamiento completado!")
        print(f"   Train Accuracy: {train_accuracy:.2%}")
        print(f"   Test Accuracy: {test_accuracy:.2%}")
        print(f"   Run ID: {run_id}")
    
    return {
        'run_id': run_id,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'should_promote': test_accuracy > 0.48
    }

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_and_evaluate,
    dag=dag,
)

def decide_promotion(**context):
    """Lee las métricas y decide si promover"""
    
    task_instance = context['task_instance']
    metrics = task_instance.xcom_pull(task_ids='train_model')
    
    print("="*60)
    print("🤔 EVALUANDO MODELO PARA PROMOCIÓN")
    print("="*60)
    print(f"Run ID: {metrics['run_id']}")
    print(f"Test Accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Threshold: 48%")
    
    if metrics['should_promote']:
        print("✅ DECISIÓN: PROMOVER A PRODUCTION")
        decision = "PROMOTE"
    else:
        print("❌ DECISIÓN: NO PROMOVER (accuracy insuficiente)")
        decision = "REJECT"
    
    print("="*60)
    
    return decision

decide_task = PythonOperator(
    task_id='decide_promotion',
    python_callable=decide_promotion,
    dag=dag,
)

def promote_to_production(**context):
    """Promueve el modelo a Production en MLflow - VERSIÓN REAL"""
    import mlflow
    from mlflow.tracking import MlflowClient
    
    task_instance = context['task_instance']
    decision = task_instance.xcom_pull(task_ids='decide_promotion')
    metrics = task_instance.xcom_pull(task_ids='train_model')
    
    print("="*60)
    print("📦 PROMOCIÓN A PRODUCTION EN MLFLOW")
    print("="*60)
    
    if decision == "PROMOTE":
        print(f"🚀 Promoviendo modelo a PRODUCTION...")
        print(f"   Run ID: {metrics['run_id']}")
        print(f"   Accuracy: {metrics['test_accuracy']:.2%}")
        
        try:
            mlflow.set_tracking_uri("http://mlflow:8080")
            client = MlflowClient()
            
            model_uri = f"runs:/{metrics['run_id']}/model"
            model_name = "wine-quality-classifier"
            
            # Registrar el modelo
            try:
                registered_model = mlflow.register_model(
                    model_uri=model_uri,
                    name=model_name
                )
                version = registered_model.version
                print(f"   ✅ Modelo registrado como versión {version}")
            except Exception as e:
                # Si ya está registrado, obtener versión
                versions = client.search_model_versions(
                    f"name='{model_name}' and run_id='{metrics['run_id']}'"
                )
                if len(versions) > 0:
                    version = versions[0].version
                    print(f"   ℹ️ Modelo ya registrado como versión {version}")
                else:
                    print(f"   ⚠️ Error al registrar: {e}")
                    raise e
            
            # Promover a Production
            print(f"   🔄 Promocionando versión {version} a PRODUCTION...")
            client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage="Production",
                archive_existing_versions=True
            )
            
            print(f"   ✅ Versión {version} está ahora en PRODUCTION")
            print(f"   📦 Versiones anteriores archivadas automáticamente")
            print(f"   🌐 Ver en: http://localhost:8080/#/models/{model_name}")
            
        except Exception as e:
            print(f"   ❌ Error durante promoción: {e}")
            import traceback
            traceback.print_exc()
            raise
    else:
        print("⏭️ Saltando promoción (modelo no calificó)")
    
    print("="*60)

promote_task = PythonOperator(
    task_id='promote_to_production',
    python_callable=promote_to_production,
    dag=dag,
)

def send_notification(**context):
    """Envía notificación del resultado"""
    
    task_instance = context['task_instance']
    decision = task_instance.xcom_pull(task_ids='decide_promotion')
    metrics = task_instance.xcom_pull(task_ids='train_model')
    
    print("="*60)
    print("📧 NOTIFICACIÓN FINAL")
    print("="*60)
    print(f"Run ID: {metrics['run_id']}")
    print(f"Test Accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Decisión: {decision}")
    
    if decision == "PROMOTE":
        print("✉️ Email: Nuevo modelo en PRODUCTION disponible")
        print("📊 Ver métricas en: http://localhost:8080")
    else:
        print("✉️ Email: Entrenamiento completado, modelo no promovido")
    
    print("="*60)

notify_task = PythonOperator(
    task_id='send_notification',
    python_callable=send_notification,
    dag=dag,
)

# Flujo
train_task >> decide_task >> promote_task >> notify_task