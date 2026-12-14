import os
import re
import time
import hashlib

import gradio as gr
from dotenv import load_dotenv
from pypdf import PdfReader
from pinecone import Pinecone, ServerlessSpec
from groq import Groq

load_dotenv()

# ---------- Config ----------
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX", "pdf-qa-bot")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBED_MODEL = "multilingual-e5-large"  # Pinecone hosted, 1024 dimensions
EMBED_DIM = 1024

CHUNK_WORDS = 250      # words per chunk
CHUNK_OVERLAP = 40     # overlapping words between chunks
TOP_K = 5              # chunks retrieved per question

if not PINECONE_API_KEY or not GROQ_API_KEY:
    raise SystemExit("Missing API keys. Copy example.env to .env and fill in your keys.")

pc = Pinecone(api_key=PINECONE_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)


# ---------- Pinecone index ----------
def get_index():
    if INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(1)
    return pc.Index(INDEX_NAME)


index = get_index()


# ---------- Embeddings ----------
def embed(texts, input_type):
    """input_type: 'passage' for document chunks, 'query' for questions."""
    vectors = []
    for i in range(0, len(texts), 64):
        batch = texts[i:i + 64]
        res = pc.inference.embed(
            model=EMBED_MODEL,
            inputs=batch,
            parameters={"input_type": input_type, "truncate": "END"},
        )
        for item in res:
            vectors.append(item["values"])
    return vectors


# ---------- PDF -> chunks ----------
def extract_chunks(pdf_path):
    reader = PdfReader(pdf_path)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        words = text.split()
        if not words:
            continue
        step = CHUNK_WORDS - CHUNK_OVERLAP
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            if len(piece.split()) > 15:  # skip tiny fragments
                chunks.append({"text": piece, "page": page_num})
            if start + CHUNK_WORDS >= len(words):
                break
    return chunks


def make_namespace(filename):
    base = re.sub(r"[^a-zA-Z0-9]", "-", os.path.splitext(filename)[0]).lower()[:40]
    short_hash = hashlib.md5(filename.encode()).hexdigest()[:6]
    return f"{base}-{short_hash}"


# ---------- Gradio handlers ----------
def process_pdf(file):
    if file is None:
        return "Please upload a PDF first.", None
    path = getattr(file, "name", file)
    filename = os.path.basename(path)

    chunks = extract_chunks(path)
    if not chunks:
        return "No text found. This may be a scanned PDF (images only).", None

    namespace = make_namespace(filename)
    vectors = embed([c["text"] for c in chunks], "passage")

    records = [
        {
            "id": f"{namespace}-{i}",
            "values": vec,
            "metadata": {"text": c["text"], "page": c["page"], "source": filename},
        }
        for i, (c, vec) in enumerate(zip(chunks, vectors))
    ]
    for i in range(0, len(records), 100):
        index.upsert(vectors=records[i:i + 100], namespace=namespace)

    time.sleep(3)  # let Pinecone finish indexing
    return f"✅ '{filename}' processed: {len(chunks)} chunks stored. Ask your questions below.", namespace


def answer_question(question, namespace):
    if not namespace:
        return "Please upload and process a PDF first.", ""
    if not question or not question.strip():
        return "Please type a question.", ""

    q_vec = embed([question], "query")[0]
    result = index.query(
        vector=q_vec, top_k=TOP_K, namespace=namespace, include_metadata=True
    )
    matches = result.matches
    if not matches:
        return "I couldn't find anything relevant in the document.", ""

    context = "\n\n".join(
        f"[Page {m.metadata['page']}]\n{m.metadata['text']}" for m in matches
    )
    system_prompt = (
        "You are a helpful assistant that answers questions about a PDF document. "
        "Use ONLY the context provided. If the answer is not in the context, say: "
        "\"I couldn't find this in the document.\" "
        "Always mention the page number(s) you used, like (Page 3)."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = response.choices[0].message.content

    sources = "\n\n".join(
        f"**Page {m.metadata['page']}** (score {m.score:.2f}): "
        f"{m.metadata['text'][:300]}..."
        for m in matches
    )
    return answer, sources


# ---------- UI ----------
with gr.Blocks(title="Chat with Your PDF") as demo:
    gr.Markdown("# 📄 Chat with Your Documents\nUpload a PDF, process it, then ask questions. Answers cite the source page.")
    namespace_state = gr.State(None)

    with gr.Row():
        pdf_file = gr.File(label="Upload PDF", file_types=[".pdf"])
        status = gr.Textbox(label="Status", interactive=False)
    process_btn = gr.Button("Process PDF", variant="primary")

    question = gr.Textbox(label="Your question", placeholder="e.g. What is the main conclusion of this paper?")
    ask_btn = gr.Button("Ask", variant="primary")
    answer = gr.Markdown(label="Answer")
    with gr.Accordion("Source chunks used", open=False):
        sources = gr.Markdown()

    process_btn.click(process_pdf, inputs=pdf_file, outputs=[status, namespace_state])
    ask_btn.click(answer_question, inputs=[question, namespace_state], outputs=[answer, sources])
    question.submit(answer_question, inputs=[question, namespace_state], outputs=[answer, sources])

if __name__ == "__main__":
    demo.launch()
