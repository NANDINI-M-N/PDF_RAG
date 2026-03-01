import os
import tempfile
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from pinecone import Pinecone, ServerlessSpec
from pydantic import BaseModel

load_dotenv()

# ---------------------------------------------------------------------------
# Langfuse prompt definition
# ---------------------------------------------------------------------------

PROMPT_NAME = "rag-pdf-qa"

# Langfuse uses {{variable}} mustache-style placeholders
PROMPT_TEMPLATE = """\
You are a helpful assistant.
Answer ONLY from the provided context.
If the context is insufficient, say you don't know.

{{context}}

Question: {{question}}\
"""


def _langfuse() -> Langfuse:
    # Reads LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_HOST from env
    return Langfuse()


def _push_prompt() -> None:
    """Create / update the RAG prompt in Langfuse on startup."""
    lf = _langfuse()
    lf.create_prompt(
        name=PROMPT_NAME,
        type="text",
        prompt=PROMPT_TEMPLATE,
        config={"model": "gpt-4o-mini", "temperature": 0.2},
        labels=["production"],
    )
    print(f"[Langfuse] Prompt '{PROMPT_NAME}' pushed successfully.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _push_prompt()
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PDF RAG API",
    description="A Retrieval-Augmented Generation API for querying PDF documents.",
    version="1.0.0",
    lifespan=lifespan,
)

INDEX_NAME = "pdf-rag"
DIMENSION = 1536


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pinecone_client() -> Pinecone:
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="PINECONE_API_KEY not set.")
    return Pinecone(api_key=api_key)


def _ensure_index(pc: Pinecone) -> None:
    existing = [i["name"] for i in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )


def _format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _langfuse_callback() -> CallbackHandler:
    # Reads LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_HOST from env
    return CallbackHandler()


def _build_rag_chain():
    """Pull prompt from Langfuse, build and return the RAG chain."""
    # Pull prompt from Langfuse — converts {{var}} → {var} for LangChain
    lf = _langfuse()
    lf_prompt = lf.get_prompt(PROMPT_NAME)
    lc_template = lf_prompt.prompt.replace("{{", "{").replace("}}", "}")

    prompt = PromptTemplate(
        template=lc_template,
        input_variables=["context", "question"],
    )

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(_format_docs),
            "question": RunnablePassthrough(),
        }
    )

    return parallel_chain | prompt | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["General"])
def root():
    return {
        "message": "PDF RAG API is running.",
        "docs": "/docs",
        "redoc": "/redoc",
    }


@app.get("/about", tags=["General"])
def about():
    return {
        "name": "PDF RAG API",
        "version": "1.0.0",
        "description": "Upload a PDF and ask questions — answers are grounded strictly in the document.",
        "stack": {
            "llm": "gpt-4o-mini",
            "embeddings": "text-embedding-3-small",
            "vector_db": "Pinecone (serverless, AWS us-east-1)",
            "framework": "LangChain + FastAPI",
            "observability": "Langfuse",
        },
        "endpoints": ["/ingest_pdf", "/query_pdf"],
    }


@app.post("/ingest_pdf", tags=["RAG"])
async def ingest_pdf(file: UploadFile = File(...)):
    """Upload a PDF file to ingest it into the Pinecone vector store."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        docs = PyPDFLoader(tmp_path).load()

        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        ).split_documents(docs)

        pc = _pinecone_client()
        _ensure_index(pc)

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            index_name=INDEX_NAME,
        )

        return {
            "message": "PDF ingested successfully.",
            "filename": file.filename,
            "pages": len(docs),
            "chunks": len(chunks),
        }
    finally:
        os.unlink(tmp_path)


class QueryRequest(BaseModel):
    question: str


@app.post("/query_pdf", tags=["RAG"])
def query_pdf(request: QueryRequest):
    """Ask a question about the ingested PDF documents."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    chain = _build_rag_chain()
    answer = chain.invoke(
        request.question,
        config={"callbacks": [_langfuse_callback()]},
    )

    return {"question": request.question, "answer": answer}
