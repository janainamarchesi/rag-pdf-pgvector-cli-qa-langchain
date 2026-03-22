import os
import sys
import time
from typing import Optional
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")
PGVECTOR_CONNECTION = os.getenv("PGVECTOR_CONNECTION")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
COLLECTION_NAME = os.getenv("PGVECTOR_COLLECTION", "mba_pdf_collection")

def _fail(message: str, code: int = 1) -> None:
    print(f"[ingest] ERRO: {message}")
    sys.exit(code)


def ingest_pdf() -> Optional[int]:
    start_time = time.perf_counter()

    # Validations
    if not PDF_PATH:
        _fail("Variável de ambiente PDF_PATH não definida no .env")
    if not PGVECTOR_CONNECTION:
        _fail("Variável de ambiente PGVECTOR_CONNECTION não definida no .env")

    pdf_path = Path(PDF_PATH)
    if not pdf_path.exists() or not pdf_path.is_file():
        _fail(f"Arquivo PDF não encontrado: {pdf_path}")

    print(f"[ingest] Iniciando ingestão do PDF: {pdf_path}")

    try:
        # Imports aqui para falhar cedo com mensagens claras
        from langchain_community.document_loaders import PyPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_openai import OpenAIEmbeddings
        from langchain_postgres import PGVector
    except Exception as import_err:
        _fail(f"Falha ao importar dependências do LangChain/PGVector: {import_err}")

    # Carrega documentos
    try:
        load_t0 = time.perf_counter()
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()
        load_dt = time.perf_counter() - load_t0
        print(f"[ingest] PDF carregado: {len(documents)} páginas em {load_dt:.2f}s")
    except Exception as load_err:
        _fail(f"Falha ao carregar PDF: {load_err}")

    # Split em chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    split_t0 = time.perf_counter()
    chunks = splitter.split_documents(documents)
    split_dt = time.perf_counter() - split_t0
    print(f"[ingest] Documento dividido em {len(chunks)} chunks em {split_dt:.2f}s")

    # Embeddings
    try:
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    except Exception as emb_err:
        _fail(f"Falha ao inicializar embeddings OpenAI ({EMBEDDING_MODEL}): {emb_err}")

    # Upsert no PGVector
    print(f"[ingest] Iniciando upsert no PGVector (coleção='{COLLECTION_NAME}')...")
    upsert_t0 = time.perf_counter()
    try:
        # from_documents cria a coleção (se necessário) e insere os vetores.
        _ = PGVector.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            connection=PGVECTOR_CONNECTION,
            use_jsonb=True,
        )
    except TypeError:
        # Fallback para variantes antigas da assinatura
        _ = PGVector.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            connection_string=PGVECTOR_CONNECTION,  # type: ignore[arg-type]
            use_jsonb=True,
        )
    except Exception as upsert_err:
        _fail(f"Falha ao inserir vetores no PGVector: {upsert_err}")
    upsert_dt = time.perf_counter() - upsert_t0
    total_dt = time.perf_counter() - start_time

    print(f"[ingest] Upsert concluído em {upsert_dt:.2f}s")
    print(f"[ingest] Ingestão finalizada. Chunks inseridos: {len(chunks)}. Tempo total: {total_dt:.2f}s")

    return len(chunks)


if __name__ == "__main__":
    ingest_pdf()