# DocuMind

Ask questions about your own documents and get answers that show **the page and line they came from**.
If the document doesn't contain the answer, DocuMind says **"I don't know"** instead of guessing.

![Screenshot placeholder: main screen](docs/screenshot-main.png)
![Screenshot placeholder: answer with citations](docs/screenshot-answer.png)

## Features

- Upload PDF, DOCX, TXT or MD files (up to 20 MB) with drag and drop and a progress bar
- Chat-style questions with citations: page, approximate line, and the exact quoted text (click a citation to expand it)
- Clear "I don't know" answers when the document has no answer
- Sidebar with all uploaded documents; switch between them or delete one
- Every question is answered on its own (no chat history is sent to the model)
- Friendly errors for scanned PDFs, wrong file types, big files, missing keys, Qdrant or Groq problems
- Dark, glassy interface with the full colour palette in CSS variables

## How it works

```mermaid
flowchart LR
    U[Upload file] --> P[Parse pages and lines]
    P --> C[Chunk with line map]
    C --> E1[FastEmbed vectors]
    E1 --> Q[(Qdrant Cloud)]
    A[Question] --> E2[FastEmbed query vector]
    E2 --> S[Search selected document]
    Q --> S
    S --> G{Best score at or above MIN_SIMILARITY?}
    G -- No --> IDK[I don't know]
    G -- Yes --> L[Groq gpt-oss-20b, temperature 0, JSON answer with quotes]
    L --> V{Quotes found word for word in the document?}
    V -- No --> IDK
    V -- Yes --> R[Answer with page and line citations]
```

## How hallucination is prevented

Telling a model "don't make things up" is not enough, so the safety is enforced in code (`backend/app/rag_pipeline.py`):

1. **Retrieval gate.** If the best matching chunk is not similar enough to the question, the model is never called.
2. **Strict prompt.** Temperature 0, answer only from labelled sources, source text treated as data (not instructions), JSON output with exact quotes.
3. **Quote verification.** Every quote must be found, word for word (ignoring case and spacing), in the retrieved document text. Quotes that can't be verified are dropped. If nothing is left, the answer becomes "I don't know".
4. **Exact location.** The page and line of each verified quote is computed from the document's own line map, not guessed by the model.

What this does and doesn't guarantee: the **quoted evidence is always real text from your document**. The one-sentence summary written around the quotes is controlled by the prompt, but it is not machine-checked word by word, so read the cited quote when accuracy matters.

## Tech stack

FastAPI and Uvicorn, Groq (`openai/gpt-oss-20b`), Qdrant Cloud, FastEmbed (`BAAI/bge-small-en-v1.5`, runs on ONNX, no PyTorch), pdfplumber, python-docx, plain HTML, CSS and JavaScript.

## Setup

### 1. Get your keys

**Qdrant Cloud (free):** sign up at https://cloud.qdrant.io, create a free cluster, and copy the **API key when it is shown** (it is displayed only once). Copy the cluster URL and add `:6333`. If you lose the key, create a new one under the cluster's **API Keys** tab.
The free tier needs no credit card, but a free cluster is **suspended after about a week without use** (and deleted after about four weeks of inactivity). If the app suddenly can't connect, reactivate the cluster in the dashboard.

**Groq:** create a key at https://console.groq.com/keys.

### 2. Install

Python 3.11 or 3.12 is recommended. From the project folder (Windows PowerShell shown, macOS/Linux in brackets):

```
python -m venv venv
venv\Scripts\activate            # [source venv/bin/activate]
pip install -r backend/requirements.txt
copy .env.example .env           # [cp .env.example .env]
```

If you use `uv`: `uv venv`, activate it, then `uv pip install -r backend/requirements.txt`.

Open `.env` and fill in `GROQ_API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY`.

### 3. Run

The server must be started **from the `backend` folder**:

```
cd backend
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. Check http://localhost:8000/api/health if something looks wrong: it shows whether Groq is configured and Qdrant answers.
The first upload is slower because the embedding model downloads once into `data/model_cache` (git-ignored).

### 4. Test

```
cd backend
pytest
```

The tests need no internet, keys or Qdrant account (they use Qdrant's in-memory mode and a fake embedder).

## Usage

1. Drop a document into the upload zone and wait for the green check.
2. Ask a question. Press Enter to send, Shift+Enter for a new line.
3. Click a citation chip to see the exact text and where it was found.
4. Use the sidebar to switch documents or delete one (this also removes its data from Qdrant).

## Project structure

```
documind/
  backend/
    app/            main.py, config.py, schemas.py, document_loader.py, chunker.py,
                    embeddings.py, vector_store.py, rag_pipeline.py, llm_client.py
    tests/          chunker, quote verification, retrieval gate, Qdrant store, API
    conftest.py     shared test setup
    requirements.txt
  frontend/         index.html, styles.css, app.js
  .env.example  .gitignore  LICENSE  README.md
```

## Tuning

- `MIN_SIMILARITY` is the main knob. Valid questions get "I don't know": lower it. Off-topic questions get answered: raise it.
- `TOP_K` and `CHUNK_SIZE` change how much text the model sees per question.
- Changing `EMBEDDING_MODEL` needs a new Qdrant collection (change `QDRANT_COLLECTION` or delete the old one) and a matching `EMBEDDING_DIM` in `config.py`.

## Known limitations

- **No OCR.** Scanned or image-only PDFs have no text to read and are rejected with a clear message.
- **Line numbers are approximate.** PDFs don't store real lines. "Line 11" means the 11th non-empty line of extracted text on that page, which can differ slightly from a PDF viewer. For DOCX, TXT and MD, "sections" are blocks of 40 non-empty lines.
- **Broad questions** such as "summarize everything" may return "I don't know", because only the best few chunks are retrieved.
- The text of your document chunks is stored in Qdrant Cloud. Don't upload documents you can't share with that service.
- Tables in PDFs may extract in a different order than they look.

## Publish to GitHub

```
git init
git add .
git status          # check that .env and venv/ are NOT listed
git commit -m "Initial commit: DocuMind"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/documind.git
git push -u origin main
```

Create the empty repository on github.com first (without a README). Never commit `.env`. If a key ever leaks, delete it in the Qdrant or Groq dashboard and create a new one.

## Future improvements

OCR for scanned PDFs, streaming answers, a PDF viewer that jumps to the cited page, a summary mode for broad questions, and sign-in so each person sees only their own documents.


