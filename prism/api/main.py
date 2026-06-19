"""PRISM FastAPI entry point."""

import uvicorn

from prism.api.routes import app

if __name__ == "__main__":
    uvicorn.run("prism.api.routes:app", host="0.0.0.0", port=8000, reload=True)
