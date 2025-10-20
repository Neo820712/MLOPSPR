"""
Modelos Pydantic para validación de datos de entrada/salida
"""
from pydantic import BaseModel, Field
from typing import Literal

class WineInput(BaseModel):
    """
    Datos de entrada para predicción de calidad de vino
    """
    alcohol: float = Field(
        ..., 
        ge=8.0, 
        le=15.0,
        description="Porcentaje de alcohol",
        example=12.5
    )
    acidity: float = Field(
        ..., 
        ge=2.0, 
        le=4.5,
        description="Nivel de acidez",
        example=3.2
    )
    sugar: float = Field(
        ..., 
        ge=0.0, 
        le=20.0,
        description="Azúcar residual en g/L",
        example=8.5
    )
    
    class Config:
        schema_extra = {
            "example": {
                "alcohol": 12.5,
                "acidity": 3.2,
                "sugar": 8.5
            }
        }

class WinePrediction(BaseModel):
    """
    Resultado de predicción
    """
    quality: Literal["bad", "medium", "good"]
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confianza de la predicción (0-1)"
    )
    model_version: str = Field(
        ...,
        description="Versión del modelo utilizado"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "quality": "good",
                "confidence": 0.85,
                "model_version": "v1.2.3"
            }
        }

class HealthResponse(BaseModel):
    """
    Respuesta de health check
    """
    status: str
    model_loaded: bool
    model_version: str | None = None