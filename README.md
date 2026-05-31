# ── Python ──────────────────────────────────────────
__pycache__/
*.py[cod]
*.pyo
*.pyd
.Python
*.egg
*.egg-info/
dist/
build/
.eggs/
.venv/
venv/
env/
.env

# ── Jupyter ─────────────────────────────────────────
.ipynb_checkpoints/
*.ipynb_checkpoints

# ── Environment & Secrets ───────────────────────────
.env
.env.*
*.env
secrets.yaml
secrets.json
config/local_*.yaml

# ── FastAPI ─────────────────────────────────────────
__pycache__/
.pytest_cache/
htmlcov/
.coverage
coverage.xml
*.cover
pytest.ini
test_results/
# Uvicorn / Gunicorn process files
*.pid
gunicorn.conf.py.local

# ── LlamaIndex ──────────────────────────────────────
storage/
storage_context/
index_store/
vector_store/
docstore/
graph_store/
*.index
*.faiss
*.bin
chroma_db/
qdrant_data/
llamaindex_cache/
.cache/
# Parsed document chunks / embeddings
parsed_nodes/
embeddings/
ingestion_cache/

# ── ML / Models ─────────────────────────────────────
*.pkl
*.pickle
*.joblib
*.h5
*.onnx
models/
checkpoints/
runs/
mlruns/

# ── Data ────────────────────────────────────────────
data/raw/
data/processed/
*.csv
*.parquet
*.feather
*.sqlite
*.db

# ── Docker ──────────────────────────────────────────
.docker/
docker-compose.override.yml

# ── Java / Spring Boot ──────────────────────────────
target/
*.class
*.jar
*.war
*.ear
.mvn/
!.mvn/wrapper/maven-wrapper.jar
.gradle/
build/

# ── IDEs ────────────────────────────────────────────
.idea/
*.iml
.vscode/
*.code-workspace
.DS_Store
Thumbs.db

# ── Airflow ─────────────────────────────────────────
airflow/logs/
airflow/plugins/__pycache__/
airflow.db
airflow.cfg
standalone_admin_password.txt

# ── Logs ────────────────────────────────────────────
logs/
*.log
*.log.*

# ── OCR / Document artifacts ────────────────────────
*.pdf
*.tmp
output/
parsed_docs/
