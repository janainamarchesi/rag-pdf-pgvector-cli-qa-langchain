PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

def search_prompt(question=None):
    # Imports e configurações tardias para falhar com mensagens claras
    import os
    from dotenv import load_dotenv
    load_dotenv()

    PGVECTOR_CONNECTION = os.getenv("PGVECTOR_CONNECTION")
    COLLECTION_NAME = os.getenv("PGVECTOR_COLLECTION", "mba_pdf_collection")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-5-nano")
    RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "similarity").strip().lower()

    if not PGVECTOR_CONNECTION:
        print("[search] ERRO: PGVECTOR_CONNECTION não definido no .env")
        return None

    try:
        from langchain_openai import OpenAIEmbeddings, ChatOpenAI
        from langchain_postgres import PGVector
    except Exception as import_err:
        print(f"[search] ERRO: Falha ao importar dependências do LangChain/PGVector: {import_err}")
        return None

    # Inicializa embeddings e vector store apontando para a mesma coleção usada na ingestão
    try:
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    except Exception as emb_err:
        print(f"[search] ERRO: Falha ao inicializar embeddings OpenAI ({EMBEDDING_MODEL}): {emb_err}")
        return None

    try:
        # Tenta múltiplas assinaturas conhecidas em diferentes versões.
        last_err = None
        for ctor in (
            # 1) Versões que aceitam argumentos posicionais: (embeddings, collection_name, connection_string, use_jsonb=...)
            lambda: PGVector(embeddings, COLLECTION_NAME, PGVECTOR_CONNECTION, use_jsonb=True),
            # 2) Versões com keywords 'embedding' + 'connection'
            lambda: PGVector(embedding=embeddings, collection_name=COLLECTION_NAME, connection=PGVECTOR_CONNECTION, use_jsonb=True),
            # 2b) Versões com keywords 'embeddings' + 'connection'
            lambda: PGVector(embeddings=embeddings, collection_name=COLLECTION_NAME, connection=PGVECTOR_CONNECTION, use_jsonb=True),
            # 3) Versões com 'embedding_function' + 'connection_string'
            lambda: PGVector(embedding_function=embeddings, collection_name=COLLECTION_NAME, connection_string=PGVECTOR_CONNECTION, use_jsonb=True),
            # 4) Versões com 'embedding' + 'connection_string'
            lambda: PGVector(embedding=embeddings, collection_name=COLLECTION_NAME, connection_string=PGVECTOR_CONNECTION, use_jsonb=True),
            # 4b) Versões com 'embeddings' + 'connection_string'
            lambda: PGVector(embeddings=embeddings, collection_name=COLLECTION_NAME, connection_string=PGVECTOR_CONNECTION, use_jsonb=True),
        ):
            try:
                vector_store = ctor()
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                vector_store = None  # type: ignore[assignment]
        if vector_store is None:
            raise last_err  # type: ignore[misc]
    except Exception as vs_err:
        print(f"[search] ERRO: Falha ao inicializar PGVector: {vs_err}")
        return None

    def _similarity_search_with_score(q: str, k: int = 10):
        try:
            if RETRIEVAL_MODE == "mmr":
                docs = vector_store.max_marginal_relevance_search(q, k=k, fetch_k=max(20, k * 2))
                # MMR não retorna score nativo; mantemos contrato de tupla com score placeholder.
                return [(doc, 0.0) for doc in docs]
            return vector_store.similarity_search_with_score(q, k=k)
        except Exception as search_err:
            print(f"[search] ERRO: Falha na busca de similaridade: {search_err}")
            return []

    def _build_context(results):
        parts = []
        for doc, score in results:
            page = None
            try:
                page = doc.metadata.get("page")
            except Exception:
                page = None
            header = f"[p.{page} | score={score:0.4f}]" if page is not None else f"[score={score:0.4f}]"
            parts.append(f"{header}\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    def _format_citations(results, max_sources: int = 3, snippet_len: int = 180) -> str:
        citations = []
        for idx, (doc, score) in enumerate(results[:max_sources], start=1):
            metadata = getattr(doc, "metadata", {}) or {}
            page = metadata.get("page")
            page_label = f"p.{page}" if page is not None else "página desconhecida"
            text = " ".join((getattr(doc, "page_content", "") or "").split())
            snippet = text[:snippet_len].rstrip()
            if len(text) > snippet_len:
                snippet += "..."
            citations.append(f"{idx}. {page_label} (score={score:0.4f}): \"{snippet}\"")
        if not citations:
            return ""
        return "Citações:\n" + "\n".join(citations)

    def _answer(q: str, k: int = 10) -> str:
        results = _similarity_search_with_score(q, k=k)
        contexto = _build_context(results)
        prompt = PROMPT_TEMPLATE.format(contexto=contexto, pergunta=q)
        try:
            llm = ChatOpenAI(model=LLM_MODEL)
            response = llm.invoke(prompt)
            answer_text = getattr(response, "content", str(response))

            # Mantém a resposta negativa padronizada intacta para casos fora de contexto.
            fallback = "Não tenho informações necessárias para responder sua pergunta."
            if answer_text.strip() == fallback:
                return answer_text

            citations = _format_citations(results)
            if citations:
                return f"{answer_text}\n\n{citations}"
            return answer_text
        except Exception as llm_err:
            return f"[search] ERRO: Falha ao invocar LLM ({LLM_MODEL}): {llm_err}"

    # Retorna um chamável (para uso no CLI). Se 'question' for passado, executa imediatamente.
    if question is None:
        return _answer
    return _answer(str(question))