# PRISM — Setup & Quickstart

---

## Prerequisites

| Requirement | Version |
|------------|---------|
| Python | 3.11+ |
| Docker | 24.0+ |
| Docker Compose | 2.0+ |
| Node.js (optional) | 18+ (for dashboard) |

---

## API Keys Required

```bash
# LLM APIs
ANTHROPIC_API_KEY=sk-ant-...          # Claude (Planner, Reflection, Curator)
OPENAI_API_KEY=sk-...                  # GPT-4o (multimodal acquisition)
GOOGLE_API_KEY=...                     # Gemini (long document processing)

# Vector Store (choose one)
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=prism-memories
# OR
QDRANT_URL=http://localhost:6333

# Graph Store
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password

# Relational + Cache
DATABASE_URL=postgresql://prism:prism@localhost:5432/prism_db
REDIS_URL=redis://localhost:6379

# Observability (optional but recommended)
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=prism-dev
```

---

## Installation

### 1. Clone and install

```bash
git clone https://github.com/your-org/prism
cd prism

# Create virtual environment
python -m venv .venv
source .venv/bin/activate       # Linux/Mac
# .venv\Scripts\activate        # Windows

# Install dependencies
pip install -e ".[dev]"
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Start infrastructure

```bash
# Starts: Neo4j, PostgreSQL, Redis, Qdrant (or use Pinecone cloud)
docker-compose up -d

# Verify all services healthy
docker-compose ps
```

### 4. Initialize databases

```bash
# Create PostgreSQL schema
python -m prism.storage.sql_store --init

# Create Neo4j indexes
python -m prism.storage.graph_store --init

# Create Pinecone/Qdrant index (if using local)
python -m prism.storage.vector_store --init
```

### 5. Run the API server

```bash
python -m prism.api.main
# Server running at http://localhost:8000
# API docs at http://localhost:8000/docs
```

---

## Docker Compose (full stack)

```yaml
# docker-compose.yml
version: '3.9'

services:
  prism-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - DATABASE_URL=postgresql://prism:prism@postgres:5432/prism_db
      - REDIS_URL=redis://redis:6379
      - NEO4J_URI=bolt://neo4j:7687
    depends_on:
      - postgres
      - redis
      - neo4j
      - qdrant

  prism-worker:
    build: .
    command: python -m prism.worker  # async Curator cycles
    environment:
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
      - DATABASE_URL=postgresql://prism:prism@postgres:5432/prism_db

  postgres:
    image: postgres:16
    environment:
      POSTGRES_DB: prism_db
      POSTGRES_USER: prism
      POSTGRES_PASSWORD: prism
    volumes:
      - postgres_data:/var/lib/postgresql/data

  redis:
    image: redis:7-alpine
    volumes:
      - redis_data:/data

  neo4j:
    image: neo4j:5
    environment:
      NEO4J_AUTH: neo4j/your-password
    ports:
      - "7474:7474"   # Neo4j browser
      - "7687:7687"   # Bolt
    volumes:
      - neo4j_data:/data

  qdrant:
    image: qdrant/qdrant
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  postgres_data:
  redis_data:
  neo4j_data:
  qdrant_data:
```

---

## Quick Test

```python
# test_prism.py
from prism.graph.state_machine import build_prism_graph

graph = build_prism_graph()

result = graph.invoke({
    "task": "Summarise the key players in the Indian EV market",
    "session_id": "test_001"
})

print(result["final_output"])
print(f"Confidence: {result['reasoning_output']['confidence']}")
print(f"Memories retrieved: {len(result['retrieved_memories'])}")
print(f"Healing cycles: {result['heal_count']}")
```

---

## pyproject.toml (dependencies)

```toml
[project]
name = "prism"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    # LLM
    "anthropic>=0.40.0",
    "openai>=1.50.0",
    "google-generativeai>=0.8.0",

    # Agent framework
    "langgraph>=0.2.0",
    "langchain>=0.3.0",
    "langchain-anthropic>=0.3.0",
    "langchain-openai>=0.2.0",
    "langsmith>=0.1.0",

    # Vector store
    "pinecone-client>=3.0.0",
    "qdrant-client>=1.10.0",

    # Graph store
    "neo4j>=5.20.0",

    # Relational + cache
    "asyncpg>=0.30.0",
    "sqlalchemy[asyncio]>=2.0.0",
    "redis[asyncio]>=5.0.0",

    # Retrieval
    "rank-bm25>=0.2.2",
    "cohere>=5.0.0",
    "ragas>=0.1.0",

    # Data validation
    "pydantic>=2.8.0",
    "instructor>=1.5.0",

    # API
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",

    # Security
    "presidio-analyzer>=2.2.0",
    "presidio-anonymizer>=2.2.0",
    "guardrails-ai>=0.5.0",

    # Observability
    "mlflow>=2.16.0",
    "prometheus-client>=0.21.0",

    # Utilities
    "tenacity>=9.0.0",
    "python-dotenv>=1.0.0",
    "tiktoken>=0.7.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.24.0",
    "pytest-cov>=5.0.0",
    "ruff>=0.6.0",
    "mypy>=1.11.0",
]
```
