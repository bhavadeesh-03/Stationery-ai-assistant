# PaperNest — Stationery Shop AI Customer Support Agent

A beginner-friendly local prototype for **PaperNest Stationery Shop** where customers can browse demo products, ask questions about shop policies and inventory, and place orders safely through an AI assistant.

> **Prototype Disclaimer:** This is a local demonstration build. All product prices, stock numbers, and FAQ policies are clearly labelled **demo data**. Do not deploy to production without adding authentication, HTTPS, privacy notices, backups, and monitoring.

---

## Architecture

```mermaid
flowchart LR
    Browser["Frontend (HTML/CSS/JS)"] -->|GET /api/products, /api/orders, /api/health| FastAPI["FastAPI Backend"]
    Browser -->|POST /api/chat + thread_id| FastAPI
    FastAPI --> Agent["PaperNestAgent (LangGraph + MemorySaver)"]
    Agent -->|Tools| DB["SQLite (data/papernest.db)"]
    Agent -->|RAG| Chroma["ChromaDB (chroma_db/)"]
    Agent -->|LLM| Groq["Groq Chat API"]
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| **HTML / CSS / JavaScript** | Responsive website, product cards, and chat UI (`textContent`-safe) |
| **Python 3.13 + FastAPI** | HTTP API, Pydantic validation, and static frontend hosting |
| **Groq API (`langchain-groq`)** | Fast LLM inference for customer support |
| **LangChain & LangGraph** | Tool calling, intent routing, and session-isolated `MemorySaver` |
| **ChromaDB** | Local vector store (`all-MiniLM-L6-v2` ONNX embeddings) for FAQ retrieval |
| **SQLite** | Local relational database for products and transactional confirmed orders |
| **pytest + httpx** | Automated unit and API tests |

---

## Folder Structure

```text
StationaryAgent.frontend/
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   └── js/app.js
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── database.py
│   ├── models.py
│   ├── agent/
│   │   ├── graph.py
│   │   ├── prompts.py
│   │   ├── state.py
│   │   └── memory.py
│   ├── tools/
│   │   ├── product_tools.py
│   │   ├── order_tools.py
│   │   └── shop_tools.py
│   └── rag/
│       ├── ingest.py
│       └── retriever.py
├── data/
│   ├── products.csv
│   └── shop_faq.csv
├── tests/
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Setup & Run Instructions (Windows PowerShell)

### 1. Prerequisites
- Python **3.13+** installed
- A valid **Groq API key**

### 2. Create & Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 3. Configure `.env`
Copy `.env.example` to `.env` and add your real Groq API key:
```powershell
Copy-Item .env.example .env
```
Edit `.env`:
```env
GROQ_API_KEY=your_real_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

### 4. Initialize Database & Ingest FAQ Data
FastAPI automatically seeds SQLite and ingests FAQs on startup, or you can run ingestion manually (use `--rebuild` after editing `data/shop_faq.csv`):
```powershell
.\.venv\Scripts\python.exe -m backend.rag.ingest --rebuild
```

### 5. Start the Application
```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --reload
```
Open your browser at:
- **Website (Frontend + API):** http://127.0.0.1:8000/

---

## API Endpoints

- `GET /api/health` -> `{"status": "ok", "agent_ready": true}`
- `GET /api/products` -> List of active demo products from SQLite
- `GET /api/orders?thread_id=<session-id>` -> Confirmed orders for that session only
- `POST /api/chat`
  ```json
  {
    "message": "Do you have blue pens?",
    "thread_id": "unique-session-id"
  }
  ```

---

## Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## Known Limitations
- **In-memory chat history**: LangGraph's `MemorySaver` stores conversation history in RAM; restarting the backend clears chat memory.
- **Demo data**: `data/products.csv` and `data/shop_faq.csv` contain sample values only.
- **No owner admin UI / auth**: Inventory updates are internal-only (`owner_update_stock`), and authentication/HTTPS/backups are required before production deployment.
