# 🧠 Litigation-GPT

> Production-grade Legal RAG Assistant for litigation / case-file analysis using custom chunking, FAISS retrieval, reranking, conversational memory, and citation-grounded responses.

---

# 📌 1. What is this Project?

Litigation-GPT is an AI-powered legal document intelligence system designed to analyze litigation files, case records, judgments, witness statements, and supporting legal documents.

It enables users to:

* Ask natural language questions over uploaded case PDFs
* Retrieve accurate legal evidence from documents
* Generate grounded answers with paragraph citations
* Handle follow-up questions using memory
* Resolve pronoun/entity follow-up queries
* Summarize legal documents
* Perform semantic search over large case files

---

# 🚀 Key Features

* Custom PDF ingestion using PyMuPDF
* Hybrid chunking (paragraph + token limit + overlap + section-aware)
* Semantic embeddings using SentenceTransformers
* FAISS vector retrieval
* Cross-encoder reranking
* Conversational memory (last N turns)
* Entity-aware follow-up query rewriting
* Citation-grounded responses
* Local LLM support via Ollama

---

# 🏗️ Architecture Diagram
![alt text](docs/architecture_diagram.png)

```"
                           ┌──────────────────────┐
                           │   Legal PDF Files    │
                           └──────────┬───────────┘
                                      │
                                      ▼
                         ┌──────────────────────────┐
                         │   PDF Text Extraction    │
                         │       (PyMuPDF)          │
                         └──────────┬──────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────┐
                     │      Hybrid Chunking         │
                     │------------------------------│
                     │ • Paragraph Based            │
                     │ • Token Limit                │
                     │ • Paragraph Overlap          │
                     │ • Section Aware Boundaries   │
                     └──────────┬───────────────────┘
                                │
                                ▼
                    ┌──────────────────────────────┐
                    │     Embedding Generation     │
                    │  (SentenceTransformers)      │
                    └───────────┬──────────────────┘
                                │
                                ▼
                    ┌──────────────────────────────┐
                    │      FAISS Vector Store      │
                    │  + Chunk Metadata Mapping    │
                    └───────────┬──────────────────┘
                                │
                  User Query    │
                       ┌────────▼───────────────┐
                       │ Query Processor        │
                       │------------------      │
                       │ • Follow-up Detect.    │ 
                       │ • Entity Resolve       │
                       │ • Query Rewrite        │
                       └────────┬───────────────┘
                                │
                                ▼
                    ┌──────────────────────────────┐
                    │   Custom Retrieval (Top-K)   │
                    │  Semantic Vector Search      │
                    └───────────┬──────────────────┘
                                │
                                ▼
                    ┌──────────────────────────────┐
                    │   Cross Encoder Reranker     │
                    │   (Top-K → Top-N)            │
                    └───────────┬──────────────────┘
                                │
                                ▼
                    ┌──────────────────────────────┐
                    │      Context Builder         │
                    │------------------------------│
                    │ • Merge Relevant Chunks      │
                    │ • Token Budget Control       │
                    │ • Remove Duplicates          │
                    └───────────┬──────────────────┘
                                │
                                ▼
                    ┌──────────────────────────────┐
                    │ Conversation Memory Engine   │
                    │------------------------------│
                    │ • Last N interactions        │
                    │ • Summarized history         │
                    │ • Entity memory              │
                    └───────────┬──────────────────┘
                                │
                                ▼
                    ┌──────────────────────────────┐
                    │        Local LLM             │
                    │         (Ollama)             │
                    └───────────┬──────────────────┘
                                │
                                ▼
                    ┌──────────────────────────────┐
                    │ Grounded Legal Response      │
                    │ + Paragraph Citations        │
                    └──────────────────────────────┘
```

---

# ⚙️ 2. Pre-Requisites

Install the following before running:

## Required Software

* Python 3.10+
* pip
* Git
* Ollama installed locally

## Required Ollama Model

Example:

```bash id="e2f63t"
ollama pull llama3
```

(Use your configured model)

---

# 📦 Python Dependencies

Install from requirements:

```bash id="n3d6rl"
pip install -r requirements.txt
```

---

# 🛠️ 3. Local Setup

## Clone Repository

```"
git clone https://github.com/yourusername/Litigation-GPT.git
cd Litigation-GPT
```

---

## Create Virtual Environment

### Mac / Linux

```"
python3 -m venv venv
source venv/bin/activate
```

### Windows

```"
python -m venv venv
venv\Scripts\activate
```

---

## Install Dependencies

```"
pip install -r requirements.txt
```

---

## Start Ollama

```"
ollama serve
```

---

## Update Config

Modify:

```
CONFIG.py
```

Set:

* file path
* model names
* top_k
* top_n
* memory window

---

# ▶️ 4. How to Run This Project

## Run Main Application

```"
python3 main.py
```

---

## Example Usage

```"
Enter your legal query:

who is Peyton Lightner?

which school did he go to?

summarize the case

what did the court conclude?
```

---

# 🧠 Example Output

```"
Answer:
Peyton Lightner attended...

Supporting Evidence:
- Para 22-24: ...

Conclusion:
...
```
## Sample Example form CLI
---
![alt text](docs/image.png)

# 📁 Project Structure

```text id="kffgrj"
Litigation-GPT/
│── litigation_gpt/
│   ├── data_ingestion/
│   ├── embedding.py
│   ├── vector_db.py
│   ├── reranker.py
│   ├── memory.py
│   ├── llm_response.py
│   ├── prompt.py
│   ├── main.py
│   └── CONFIG.py
│
│── requirements.txt
│── README.md
│── LICENSE
```

---

# 🔥 Future Improvements - In Progress

* Caching
* Multi-document reasoning
* OCR for scanned PDFs
* Web UI (FastAPI + React)
* Legal benchmark evaluation suite
* Multi-user session memory

