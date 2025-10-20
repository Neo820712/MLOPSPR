"""
Tests para la API de predicción de vinos
"""
import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

class TestHealthEndpoint:
    """Tests para el endpoint /health"""
    
    def test_health_check_returns_200(self):
        """Verifica que el health check retorna 200"""
        response = client.get("/health")
        assert response.status_code == 200
    
    def test_health_check_structure(self):
        """Verifica la estructura de la respuesta de health"""
        response = client.get("/health")
        data = response.json()
        
        assert "status" in data
        assert "model_loaded" in data
        assert isinstance(data["model_loaded"], bool)


class TestRootEndpoint:
    """Tests para el endpoint raíz /"""
    
    def test_root_returns_200(self):
        """Verifica que el root endpoint retorna 200"""
        response = client.get("/")
        assert response.status_code == 200
    
    def test_root_has_endpoints_info(self):
        """Verifica que el root tiene info de endpoints"""
        response = client.get("/")
        data = response.json()
        
        assert "message" in data
        assert "endpoints" in data
        assert "/predict" in str(data["endpoints"])


class TestPredictEndpoint:
    """Tests para el endpoint /predict"""
    
    def test_predict_with_valid_data(self):
        """Verifica predicción con datos válidos"""
        payload = {
            "alcohol": 12.5,
            "acidity": 3.2,
            "sugar": 8.5
        }
        
        response = client.post("/predict", json=payload)
        
        # Si el modelo no está cargado, puede retornar 503
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "quality" in data
            assert "confidence" in data
            assert "model_version" in data
            assert data["quality"] in ["bad", "medium", "good"]
    
    def test_predict_rejects_invalid_alcohol(self):
        """Verifica que rechaza alcohol fuera de rango"""
        payload = {
            "alcohol": 20.0,  # Fuera de rango [8-15]
            "acidity": 3.2,
            "sugar": 8.5
        }
        
        response = client.post("/predict", json=payload)
        assert response.status_code == 422  # Validation error
    
    def test_predict_rejects_missing_fields(self):
        """Verifica que rechaza datos incompletos"""
        payload = {
            "alcohol": 12.5,
            # Faltan acidity y sugar
        }
        
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
    
    def test_predict_rejects_wrong_types(self):
        """Verifica que rechaza tipos de datos incorrectos"""
        payload = {
            "alcohol": "not a number",
            "acidity": 3.2,
            "sugar": 8.5
        }
        
        response = client.post("/predict", json=payload)
        assert response.status_code == 422


class TestBatchPredictEndpoint:
    """Tests para el endpoint /predict/batch"""
    
    def test_batch_predict_with_valid_data(self):
        """Verifica predicción batch con datos válidos"""
        payload = [
            {
                "alcohol": 12.5,
                "acidity": 3.2,
                "sugar": 8.5
            },
            {
                "alcohol": 10.0,
                "acidity": 4.0,
                "sugar": 12.0
            }
        ]
        
        response = client.post("/predict/batch", json=payload)
        
        # Puede retornar 503 si modelo no cargado
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert len(data["predictions"]) == 2
    
    def test_batch_predict_empty_list(self):
        """Verifica comportamiento con lista vacía"""
        payload = []
        
        response = client.post("/predict/batch", json=payload)
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert len(data["predictions"]) == 0


class TestModelInfoEndpoint:
    """Tests para el endpoint /model/info"""
    
    def test_model_info_returns_200(self):
        """Verifica que model info retorna 200"""
        response = client.get("/model/info")
        assert response.status_code == 200
    
    def test_model_info_structure(self):
        """Verifica estructura de model info"""
        response = client.get("/model/info")
        data = response.json()
        
        assert "loaded" in data
        assert isinstance(data["loaded"], bool)


class TestInputValidation:
    """Tests de validación de inputs"""
    
    @pytest.mark.parametrize("alcohol,acidity,sugar,should_pass", [
        (12.5, 3.2, 8.5, True),   # Valores válidos
        (8.0, 2.0, 0.0, True),    # Límites inferiores
        (15.0, 4.5, 20.0, True),  # Límites superiores
        (7.9, 3.2, 8.5, False),   # Alcohol muy bajo
        (15.1, 3.2, 8.5, False),  # Alcohol muy alto
        (12.5, 1.9, 8.5, False),  # Acidez muy baja
        (12.5, 4.6, 8.5, False),  # Acidez muy alta
        (12.5, 3.2, -0.1, False), # Azúcar negativo
        (12.5, 3.2, 20.1, False), # Azúcar muy alto
    ])
    def test_input_ranges(self, alcohol, acidity, sugar, should_pass):
        """Tests parametrizados de validación de rangos"""
        payload = {
            "alcohol": alcohol,
            "acidity": acidity,
            "sugar": sugar
        }
        
        response = client.post("/predict", json=payload)
        
        if should_pass:
            assert response.status_code in [200, 503]
        else:
            assert response.status_code == 422