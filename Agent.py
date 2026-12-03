from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

 
embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectorstore = Chroma(
    collection_name="docs",
    embedding_function=embeddings,
    persist_directory="chroma_superstore"
)
print("Stored documents:", vectorstore._collection.count())


llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)

 
def ask(question, k=5):
    results = vectorstore.similarity_search(question, k=k)
    context = "\n\n".join(r.page_content for r in results)

    prompt = f"""You are a helpful assistant with access to Superstore sales records.

Instructions:
- If the question is about the sales data, answer using the records below. If the records don't contain the exact answer, give the closest answer you can from them and mention briefly what it is based on.
- If the question is a general question (not related to the sales data), ignore the records and answer it normally from your own knowledge.
- Never reply with just "I don't know". Always give your best answer.
- Answer in the same language as the question.

Records:
{context}

Question: {question}
Answer:"""

    answer = llm.invoke(prompt).content
    sources = [r.metadata["source"] for r in results]
    return answer, sources


while True:
    question = input("\nQuestion (or 'exit'): ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue

    answer, sources = ask(question)
    print("\nAnswer:", answer)
