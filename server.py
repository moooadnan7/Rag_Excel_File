from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

app = FastAPI()

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(
    collection_name="docs",
    embedding_function=embeddings,
    persist_directory="chroma_superstore",
)
llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)
print("Stored documents:", vectorstore._collection.count())


class Question(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/chat")
def chat(body: Question):
    results = vectorstore.similarity_search(body.question, k=5)
    context = "\n\n".join(r.page_content for r in results)

    prompt = f"""You are a helpful assistant. You can answer any question.

Rules:
1. If the question is about sales data, orders, customers or products, use the records below and give the closest answer. State what it is based on.
2. If the question is general (geography, science, definitions, etc.), ignore the records and answer from your own knowledge.
3. Never say "I don't know" or "the records do not contain". Always give a direct answer.
4. Answer in the same language as the question.

Records:
{context}

Question: {body.question}
Answer:"""

    answer = llm.invoke(prompt).content
    sources = [r.metadata.get("source", "") for r in results]
    return {"answer": answer, "sources": sources}
