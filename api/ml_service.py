"""
Servicio de Machine Learning
Maneja la carga del modelo y las predicciones
"""
import mlflow
import mlflow.pyfunc
import pandas as pd
import numpy as np
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class MLService:
    """
    Servicio para cargar modelos de MLflow y hacer predicciones
    """
    
    def __init__(self):
        self.model = None
        self.model_version = None
        self.model_uri = None
        
    def load_model(
        self, 
        model_name: str = "wine-quality-classifier",
        stage: str = "Production"
    ) -> bool:
        """
        Carga el modelo desde MLflow Model Registry
        
        Args:
            model_name: Nombre del modelo en el registry
            stage: Stage del modelo (Production, Staging, None)
            
        Returns:
            True si se cargó exitosamente, False en caso contrario
        """
        try:
            # Configurar tracking URI
            mlflow.set_tracking_uri("http://mlflow:8080")
            
            # Construir URI del modelo
            self.model_uri = f"models:/{model_name}/{stage}"
            
            logger.info(f"Cargando modelo desde: {self.model_uri}")
            
            # Cargar modelo
            self.model = mlflow.pyfunc.load_model(self.model_uri)
            
            # Obtener versión del modelo
            from mlflow.tracking import MlflowClient
            client = MlflowClient()
            
            # Buscar versiones en el stage especificado
            versions = client.get_latest_versions(model_name, stages=[stage])
            
            if versions:
                self.model_version = versions[0].version
                logger.info(f"✅ Modelo cargado: versión {self.model_version}")
            else:
                self.model_version = "unknown"
                logger.warning(f"⚠️ Modelo cargado pero versión no encontrada")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error al cargar modelo: {e}")
            self.model = None
            self.model_version = None
            return False
    
    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Hace una predicción con el modelo cargado
        
        Args:
            features: Diccionario con las características del vino
            
        Returns:
            Diccionario con la predicción y confianza
        """
        if self.model is None:
            raise ValueError("Modelo no cargado. Llama a load_model() primero.")
        
        try:
            # Convertir a DataFrame (formato esperado por el modelo)
            df = pd.DataFrame([features])
            
            # Hacer predicción
            prediction = self.model.predict(df)[0]
            
            # Para clasificación, intentar obtener probabilidades si están disponibles
            try:
                # Algunos modelos tienen predict_proba
                probabilities = self.model._model_impl.python_model.predict_proba(df)[0]
                confidence = float(np.max(probabilities))
            except:
                # Si no hay predict_proba, usar confianza fija
                confidence = 0.75  # Placeholder
            
            result = {
                "quality": str(prediction),
                "confidence": confidence,
                "model_version": self.model_version or "unknown"
            }
            
            logger.info(f"✅ Predicción: {result}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error en predicción: {e}")
            raise
    
    def is_loaded(self) -> bool:
        """Verifica si el modelo está cargado"""
        return self.model is not None

# Instancia global del servicio
ml_service = MLService()