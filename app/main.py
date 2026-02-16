from fastapi import FastAPI
from app.api.routes import router
from app.ingestion.embedding import EmbeddingModel
from app.ingestion.chunking import AdaptiveChunker
from app.retrieval.semantic import SemanticRetriever

import os

app = FastAPI(title="Adaptive RAG Auto Optimizer")

# ---- Load and Index Data on Startup ----
@app.on_event("startup")
def load_documents():
    embedder = EmbeddingModel()
    chunker = AdaptiveChunker()

    with open("data/sample.txt", "r", encoding="utf-8") as f:
        text = f.read()

    documents = chunker.chunk(text)
    embeddings = embedder.embed_documents(documents)
    retriever = SemanticRetriever(embeddings)

    app.state.embedder = embedder
    app.state.retriever = retriever
    app.state.documents = documents


app.include_router(router)
