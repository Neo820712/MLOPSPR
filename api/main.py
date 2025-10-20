"""
API FastAPI para servir predicciones del modelo de vinos
"""
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import logging
from contextlib import asynccontextmanager

from api.models import WineInput, WinePrediction, HealthResponse
from api.ml_service import ml_service

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Lifecycle: cargar modelo al iniciar
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager: se ejecuta al iniciar y cerrar la app
    """
    # Startup
    logger.info("🚀 Iniciando API...")
    logger.info("📦 Cargando modelo desde MLflow...")
    
    success = ml_service.load_model(
        model_name="wine-quality-classifier",
        stage="Production"
    )
    
    if success:
        logger.info("✅ Modelo cargado exitosamente")
    else:
        logger.warning("⚠️ No se pudo cargar el modelo")
    
    yield  # La app corre aquí
    
    # Shutdown
    logger.info("👋 Cerrando API...")

# Crear app FastAPI
app = FastAPI(
    title="Wine Quality Prediction API",
    description="API para predecir la calidad de vinos basada en sus características químicas",
    version="1.0.0",
    lifespan=lifespan
)

# CORS (para permitir requests desde otros dominios)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, especificar dominios permitidos
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== ENDPOINTS ====================

@app.get("/")
async def root():
    """
    Endpoint raíz - información de la API
    """
    return {
        "message": "Wine Quality Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check - verifica que la API y el modelo estén funcionando
    """
    is_loaded = ml_service.is_loaded()
    
    return HealthResponse(
        status="healthy" if is_loaded else "unhealthy",
        model_loaded=is_loaded,
        model_version=ml_service.model_version
    )

@app.post("/predict", response_model=WinePrediction, status_code=status.HTTP_200_OK)
async def predict(wine: WineInput):
    """
    Predice la calidad de un vino basándose en sus características
    
    Args:
        wine: Características del vino (alcohol, acidity, sugar)
        
    Returns:
        Predicción de calidad (bad, medium, good) con confianza
    """
    # Verificar que el modelo esté cargado
    if not ml_service.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modelo no disponible. Intenta más tarde."
        )
    
    try:
        # Convertir input a diccionario
        features = wine.model_dump()
        
        # Hacer predicción
        result = ml_service.predict(features)
        
        # Retornar como WinePrediction
        return WinePrediction(**result)
        
    except Exception as e:
        logger.error(f"Error en predicción: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error al hacer predicción: {str(e)}"
        )

@app.post("/predict/batch")
async def predict_batch(wines: list[WineInput]):
    """
    Predice la calidad de múltiples vinos
    
    Args:
        wines: Lista de características de vinos
        
    Returns:
        Lista de predicciones
    """
    if not ml_service.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modelo no disponible"
        )
    
    try:
        predictions = []
        
        for wine in wines:
            features = wine.model_dump()
            result = ml_service.predict(features)
            predictions.append(result)
        
        return {"predictions": predictions}
        
    except Exception as e:
        logger.error(f"Error en batch prediction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error en predicción batch: {str(e)}"
        )

@app.get("/model/info")
async def model_info():
    """
    Información sobre el modelo actual
    """
    if not ml_service.is_loaded():
        return {
            "loaded": False,
            "message": "No hay modelo cargado"
        }
    
    return {
        "loaded": True,
        "model_version": ml_service.model_version,
        "model_uri": ml_service.model_uri,
        "model_name": "wine-quality-classifier",
        "stage": "Production"
    }

# Manejo de errores global
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """
    Manejador global de excepciones
    """
    logger.error(f"Error no manejado: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Error interno del servidor"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)