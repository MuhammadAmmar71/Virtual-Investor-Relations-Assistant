# 🤖 Virtual Investor Relations Assistant

An AI-powered multi-agent system designed to answer investor queries by intelligently classifying, routing, and responding to both quantitative financial and qualitative narrative questions — with full citation support and hallucination handling.

---

## 🧠 System Architecture

The system is built around a **3-agent LLM pipeline**:

| Agent | Role |
|-------|------|
| **Router Agent** | Classifies incoming investor queries as quantitative (financial metrics, ratios, figures) or qualitative (strategy, risk, narrative) and routes them to the appropriate specialist agent |
| **Quant Agent** | Handles numerical financial analysis using tool-based reasoning — computes metrics, interprets financial statements, and performs calculations |
| **Qual Agent** | Handles narrative questions by retrieving and synthesizing information from processed reports and filings using the RAG pipeline |

---

## ✨ Key Features

- **3-Agent LLM System** — Router, Quant, and Qual agents collaborate to answer a wide range of investor questions with specialized reasoning
- **Local RAG Pipeline** — Processes financial statements and investor reports locally; chunks, embeds, and indexes documents in a ChromaDB vector store for semantic retrieval
- **Tool-Based Financial Reasoning** — The Quant agent uses structured tools to perform financial analysis rather than relying on ungrounded generation
- **Citation-Backed Responses** — All answers are grounded in source documents, with citations provided so users can verify claims
- **Hallucination & Refusal Handling** — The system detects when it lacks sufficient information and gracefully refuses to answer rather than generating unsupported content

---

## 🗂️ Project Structure

```
Virtual-Investor-Relations-Assistant/
├── app/               # Streamlit UI and application entrypoint
├── src/               # Core logic: agents, RAG pipeline, tools
├── config/            # Configuration files and settings
├── .cursor/           # Cursor IDE settings
├── requirements.txt   # Python dependencies
└── .gitignore
```

---

## 🛠️ Tech Stack

| Category | Libraries |
|----------|-----------|
| **UI** | Streamlit |
| **LLM / Inference** | Ollama, OpenAI |
| **Vector Store** | ChromaDB |
| **Embeddings** | Sentence Transformers, Torchvision |
| **PDF Processing** | pypdf, pdfplumber, pdf2image, pytesseract |
| **Fuzzy Matching** | RapidFuzz |
| **Data** | Pandas, NumPy |
| **Config** | python-dotenv |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.com/) installed and running locally (for local LLM inference)
- Tesseract OCR installed (for scanned PDF support)

### Installation

```bash
# Clone the repository
git clone https://github.com/MuhammadAmmar71/Virtual-Investor-Relations-Assistant.git
cd Virtual-Investor-Relations-Assistant

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Copy or create a `.env` file in the root directory and set your API keys and model configurations:

```env
OPENAI_API_KEY=your_key_here   # if using OpenAI models
# Add any other config variables here
```

### Running the App

```bash
streamlit run app/main.py
```

---

## 💡 How It Works

1. **Document Ingestion** — Financial statements and investor reports (PDFs) are loaded, parsed, chunked, and embedded into a local ChromaDB vector store.
2. **Query Routing** — When a user submits a query, the Router Agent classifies it as quantitative or qualitative.
3. **Specialized Response**
   - *Quant queries* → Quant Agent uses tool-based reasoning to compute and return financial metrics.
   - *Qual queries* → Qual Agent performs semantic retrieval from the vector store and synthesizes a cited answer.
4. **Hallucination Handling** — If retrieved context is insufficient, the system explicitly refuses to generate an unsupported answer.

---

## 📄 License

This project is open source. See the repository for details.

---

## 👤 Author

**Muhammad Ammar**
[GitHub](https://github.com/MuhammadAmmar71)
