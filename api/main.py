from fastapi import FastAPI

from api.routes import router

app = FastAPI(
    title="Adaptive Recommendation System"
)

app.include_router(router)