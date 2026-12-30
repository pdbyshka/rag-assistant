import os
import glob
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

load_dotenv()

client = OpenAI(
    base_url="https://polza.ai/api/v1",
    api_key=os.environ["POLZA_API_KEY"],
)

MODEL = "deepseek/deepseek-v4.1-flash"
CHROMA_PATH = "chroma_db"
COLLECTION = "documents"

embedder = SentenceTransformer("all-MiniLM-L6-v2")


def load_documents(folder: str) -> list[str]:
    texts = []
    for path in glob.glob(os.path.join(folder, "*")):
        if path.endswith(".pdf"):
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            texts.append(text)
        elif path.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                texts.append(f.read())
    return texts


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 128) -> list[str]:
    """Режет текст по абзацам, а не по символам."""
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) <= chunk_size:
            current += "\n" + para if current else para
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks


def build_index(folder: str = "docs") -> None:
    texts = load_documents(folder)
    if not texts:
        print("Нет документов в папке docs/")
        return

    chroma = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma.get_or_create_collection(COLLECTION)

    all_chunks = []
    for text in texts:
        all_chunks.extend(chunk_text(text, chunk_size=1024, overlap=128))

    embeddings = embedder.encode(all_chunks).tolist()
    ids = [f"chunk-{i}" for i in range(len(all_chunks))]

    collection.add(documents=all_chunks, embeddings=embeddings, ids=ids)
    print(f"Индекс построен: {len(all_chunks)} фрагментов")


def retrieve(question: str, top_k: int = 5) -> list[str]:
    chroma = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma.get_or_create_collection(COLLECTION)

    q_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=q_embedding, n_results=top_k)
    return results["documents"][0] if results["documents"] else []


def answer(question: str) -> str:
    chunks = retrieve(question)
    if not chunks:
        return "Не нашёл информации в документах."

    context = "\n\n---\n\n".join(chunks)
    prompt = f"""Ответь на вопрос, используя ТОЛЬКО приведённый контекст.
Если в контексте нет ответа — скажи «В документах нет информации об этом».

Контекст:
{context}

Вопрос: {question}"""

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    answer_text = resp.choices[0].message.content

    # Показываем источники (первые 200 символов каждого фрагмента)
    sources = "\n\n".join(f"— {c[:200]}..." for c in chunks)
    return f"{answer_text}\n\nИсточники:\n{sources}"


if __name__ == "__main__":
    if not os.path.exists(CHROMA_PATH):
        print("Строим индекс...")
        build_index()

    print("RAG-помощник запущен. Введите вопрос (exit для выхода):")
    while True:
        q = input("Вы: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        print(f"AI: {answer(q)}")