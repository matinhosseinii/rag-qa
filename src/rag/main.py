import uvicorn
from fastapi import FastAPI

from rag.api.conversations import admin_router, router as conversation_router
from rag.api.qa import router as qa_router
from rag.api.retrieval import router as retrieval_router
from rag.api.routes import router
from rag.api.webhooks import router as webhook_router
from rag.config import get_settings
from rag.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    application = FastAPI(title=settings.app_name)
    application.include_router(router)
    application.include_router(webhook_router)
    application.include_router(retrieval_router)
    application.include_router(qa_router)
    application.include_router(conversation_router)
    application.include_router(admin_router)
    return application


app = create_app()


def run() -> None:
    uvicorn.run("rag.main:app", host="0.0.0.0", port=8000)
