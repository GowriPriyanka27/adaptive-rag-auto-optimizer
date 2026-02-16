from fastapi import APIRouter, Request
from app.llm.generator import LLMGenerator
from app.retrieval.adaptive_controller import AdaptiveController

router = APIRouter()
llm = LLMGenerator()
controller = AdaptiveController()

@router.post("/query")
def query_system(payload: dict, request: Request):
    question = payload.get("question")

    embedder = request.app.state.embedder
    retriever = request.app.state.retriever
    documents = request.app.state.documents

    query_embedding = embedder.embed_query(question)

    indices = retriever.search(query_embedding, top_k=controller.top_k)

    retrieved = [documents[i] for i in indices]

    score = controller.evaluate_retrieval(retrieved, question)
    controller.adjust(score)

    context = "\n".join(retrieved)

    answer = llm.generate(context, question)

    return {
        "retrieved_docs": retrieved,
        "top_k_used": controller.top_k,
        "retrieval_score": score,
        "response": answer
    }
