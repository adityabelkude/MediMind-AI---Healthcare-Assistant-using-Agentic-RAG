# 🏥 Healthcare Assistant — Agentic RAG

A fully local, end-to-end AI-powered Healthcare Assistant built with:

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit |
| **LLM** | Ollama (`llama3.2:latest`) |
| **Embeddings** | Ollama `nomic-embed-text` *(falls back to sentence-transformers)* |
| **Vector Store** | FAISS (local, no cloud) |
| **Agent Workflow** | LangGraph multi-agent pipeline |
| **Framework** | LangChain + LangGraph |

---

## 📁 Project Structure

```
Healthcare_AI_Chatbot/
├── app.py              # Streamlit frontend (ChatGPT-style UI)
├── agent.py            # LangGraph multi-agent workflow
├── rag_pipeline.py     # Document loading, chunking, FAISS indexing
├── utils.py            # Shared helpers (cleaning, disclaimers, etc.)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🚀 Installation Guide

### Step 1 — Install Ollama

**Windows / macOS:**
Download from https://ollama.com/download and run the installer.

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### Step 2 — Pull required models

Open a terminal and run:

```bash
# Main LLM
ollama pull llama3.2:latest

# Embeddings model (recommended)
ollama pull nomic-embed-text
```

### Step 3 — Start the Ollama server

```bash
ollama serve
```

> Keep this terminal open while using the app.

### Step 4 — Set up Python environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 5 — Run the app

```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## 🤖 Agent Architecture

```
User Query
    │
    ▼
┌─────────────┐
│ RouterAgent │  ← LLM decides: need documents or not?
└──────┬──────┘
       │
  ┌────┴────┐
  ▼         ▼
Direct    Retriever
Answer    Agent ← searches FAISS
  │         │
  └────┬────┘
       ▼
  RAG Answer Agent ← grounds answer in context
       │
       ▼
  Response Formatter ← adds disclaimer + sources
       │
       ▼
   Final Answer
```

### Routing Logic

| Query Type | Route |
|---|---|
| General knowledge ("What is diabetes?") | Direct |
| File-specific ("Summarise my report") | Retrieval |
| Greetings / small talk | Direct |
| Clinical details from uploaded docs | Retrieval |

---

## 💬 Sample Test Queries

### General medical knowledge
```
What are the early symptoms of Type 2 diabetes?
Explain how hypertension is treated.
What does a CBC blood test measure?
What is the difference between viral and bacterial infections?
```

### After uploading a document
```
Summarise the key findings in the uploaded report.
What medications are mentioned in the document?
What does the patient's diagnosis indicate?
List all the lab values from the report.
```

### Edge cases
```
Hello, how are you?           → polite greeting, direct answer
What is 2+2?                  → general, direct answer
What is my prognosis?         → medical → disclaimer added
```

---

## ⚙️ Configuration Tips

### Change the LLM model
In `agent.py`, find `_get_llm()` and change:
```python
model="llama3.2:latest"
# to any model you have pulled, e.g.:
model="mistral:latest"
model="llama3.1:8b"
```

### Adjust chunk size
In `rag_pipeline.py`:
```python
RecursiveCharacterTextSplitter(
    chunk_size=800,    # increase for longer context
    chunk_overlap=150, # increase for more continuity
)
```

### Number of retrieved chunks
In `rag_pipeline.py`:
```python
def get_retriever(self, k: int = 4):  # increase k for more context
```

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---|---|
| `Connection refused` on Ollama | Run `ollama serve` in a terminal |
| Model not found | Run `ollama pull llama3.2:latest` |
| Slow responses | Use a smaller model (`llama3.2:1b`) |
| FAISS import error | Run `pip install faiss-cpu` |
| PDF load error | Run `pip install pypdf` |
| Embedding fallback warning | Normal – app uses sentence-transformers instead |

---

## ⚕️ Medical Disclaimer

This application is for **educational and informational purposes only**. It does not constitute medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for any medical decisions.

---

## 📄 License

MIT — free to use and modify for personal and educational projects.
