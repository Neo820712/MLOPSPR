$readme = @"
# 🍷 Wine Quality Prediction - MLOps

[![CI Pipeline](https://github.com/Neo820712/MLOPSPR/actions/workflows/ci.yml/badge.svg)](https://github.com/Neo820712/MLOPSPR/actions/workflows/ci.yml)

Sistema completo de MLOps para predicción de calidad de vinos.

## 🚀 Stack

- FastAPI - API REST
- MLflow - Model tracking
- Airflow - Orchestration
- Docker - Containerization
- Pytest - Testing

## 🧪 Tests

\`\`\`bash
pytest
\`\`\`

**21 tests** - 100% passing ✅

## 🌐 Servicios

- API: http://localhost:8000/docs
- MLflow: http://localhost:8080
- Airflow: http://localhost:8081

## 📊 CI/CD

GitHub Actions ejecuta automáticamente:
- ✅ Tests
- ✅ Linting
- ✅ Docker build

En cada push a \`main\`.
"@

$readme | Out-File -FilePath "README.md" -Encoding utf8