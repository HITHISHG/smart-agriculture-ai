from src.api.routers.ml_router      import router as ml_router
from src.api.routers.lstm_router    import router as lstm_router
from src.api.routers.cnn_router     import router as cnn_router
from src.api.routers.nlp_router     import router as nlp_router
from src.api.routers.agent_router   import router as agent_router
from src.api.routers.history_router import router as history_router

__all__ = [
    "ml_router", "lstm_router", "cnn_router",
    "nlp_router", "agent_router", "history_router",
]
