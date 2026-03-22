# Solução RAG (PDF → PGVector) com CLI de perguntas e respostas usando LangChain, OpenAI e PostgreSQL/pgVector.

## Pré-requisitos

- Docker e Docker Compose
- Python 3.10+ e `pip`
- Conta/chave da OpenAI

## Variáveis de ambiente
Crie um arquivo `.env` na raiz do projeto com base em `env.example`:

```
OPENAI_API_KEY=coloque_sua_chave_aqui
PDF_PATH=document.pdf
PGVECTOR_CONNECTION=postgresql+psycopg://postgres:postgres@localhost:5433/rag
# Opcionais (possuem padrões sensatos)
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-5-nano
PGVECTOR_COLLECTION=mba_pdf_collection
# similarity (padrao) ou mmr (mais diversidade de contexto)
RETRIEVAL_MODE=similarity
```

Coloque o seu PDF como `document.pdf` na raiz do projeto (ou ajuste `PDF_PATH`).

## Como executar

1) Subir o banco com pgvector

```bash
docker compose up -d
```

2) Criar e ativar o ambiente virtual

- macOS/Linux:

```bash
python -m venv venv && source venv/bin/activate
```

- Windows PowerShell:

```powershell
python -m venv venv
./venv/Scripts/Activate.ps1
```

3) Instalar dependências

```bash
pip install -r requirements.txt
```

4) Ingestão do PDF (cria chunks, gera embeddings e salva no PGVector)

```bash
python src/ingest.py
```

5) Fazer perguntas via CLI (busca k=10 + LLM com contexto)

```bash
python src/chat.py
```

Digite sua pergunta e pressione Enter. Para sair, use `:q` ou `exit`.

## Notas

- Porta do Postgres (host): mapeada para `5433` no `docker-compose.yml`. O `.env` já aponta para `localhost:5433`.
- Use o mesmo `collection_name` interno (padrão no código) entre ingestão e consulta.
- Se o banco ainda estiver inicializando, aguarde alguns segundos após o `docker compose up -d` antes de rodar a ingestão.
- Em perguntas fora do contexto do PDF, a resposta seguirá a negativa definida no prompt do `src/search.py`.
- Se quiser mais diversidade de chunks na busca, use `RETRIEVAL_MODE=mmr`.

## Solução de problemas

- Docker Desktop: é necessário que o Docker Desktop esteja aberto e com “Engine running”.
- Compose: em instalações antigas pode ser `docker-compose` (com hífen).
- Sem conexão com o banco: confirme `docker compose ps`, porta `5433` e `PGVECTOR_CONNECTION`.
- `OPENAI_API_KEY` ausente ou inválida: crie/atualize o `.env` e reabra o terminal.
- `PDF_PATH` inválido: verifique o caminho no `.env` e a existência do arquivo.
- PowerShell (Windows): se aparecer erro de execução ao ativar o venv (`Activate.ps1`), rode:
  - Temporário (apenas nesta sessão): `Set-ExecutionPolicy -Scope Process Bypass`
  - Persistente (somente para o usuário atual): `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
