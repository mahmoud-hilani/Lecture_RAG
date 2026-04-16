# Lecture Saver: AI-Powered Academic Assistant 🎓

An intelligent, Retrieval-Augmented Generation (RAG) system designed to help university students query their course materials (PDF lectures) in natural language. The system extracts text from lecture slides, builds a searchable vector database, and leverages Large Language Models (LLMs) to provide precise, academic answers backed by exact source citations.

---

## 🎯 Project Overview

**Lecture Saver** bridges the gap between static educational materials and interactive learning. Instead of manually searching through hundreds of slides to find a specific concept, students can ask questions naturally and receive a synthesized answer along with the exact slide numbers where the information was found. 

This project demonstrates a production-level understanding of applied Natural Language Processing (NLP), vector search, and LLM orchestration.

---

## 🧠 Methodology & Architecture

The application is built upon a robust RAG architecture, separated into two main pipelines: **Ingestion** and **Retrieval & Generation**.

### 1. Data Ingestion Pipeline
* **Document Parsing:** The system uses `pypdf` to programmatically extract raw text from PDF files, keeping track of metadata such as the source filename and page numbers.
* **Intelligent Chunking:** To ensure context is preserved without exceeding context token limits, the text is divided into chunks (default size: 800 characters) with an overlap (200 characters). This sliding window approach prevents critical information from being cut off at chunk boundaries.

### 2. Knowledge Base Creation (Vector DB)
* **Embedding Model:** Uses the `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` model to map the text chunks into rich, high-dimensional vector representations. A multilingual model was specifically chosen to handle courses taught in Arabic, English, or a mix of both.
* **Vector Storage:** Embeddings and their corresponding metadata (text preview, source file, page number) are stored in **ChromaDB**, an open-source embedding database optimized for fast nearest-neighbor search.

### 3. Retrieval & Generation Pipeline
* **Semantic Search:** When a user asks a question, the query is embedded using the same MiniLM model. The system then queries ChromaDB to find the top $K$ most semantically similar chunks (cosine similarity/L2 distance).
* **LLM Orchestration:** The retrieved context is formatted and injected into a carefully crafted system prompt.
* **Inference Engine:** The prompt is sent to a Cloud-hosted LLM via the **Groq API** (using `llama-3.1-8b-instant`). Groq's LPU architecture ensures incredibly fast generation, making the application feel instantaneous and responsive.
* **Strict Grounding:** The LLM is strictly instructed via prompt engineering to *only* answer based on the provided context, minimizing hallucinations. It also appends source citations (e.g., `Lecture_3.pdf [Page = 5]`) to the final output, ensuring academic integrity.

---

## 🛠️ Technology Stack

* **Language:** Python
* **LLM / Inference:** Meta Llama 3.1 8B (via Groq API for ultra-fast inference)
* **Vector Database:** ChromaDB
* **Embeddings:** HuggingFace `SentenceTransformers` (Multilingual MiniLM)
* **Document Processing:** `pypdf`
* **Data Management:** Python `dataclasses` for clean, typed data structures

---

## 📈 Key Features Showcase

- **Multilingual Support:** Seamlessly handles queries and documents in Arabic and English.
- **Accurate Citations:** Every generated answer is mathematically grounded in the text and returns exact page numbers, making manual verification easy.
- **High Performance:** Integrates Groq API for blazing-fast token generation and ChromaDB for sub-millisecond vector lookups.
- **Scalable Architecture:** Object-Oriented design (`DocumentProcessor`, `VectorDatabase`, `LLMHandler`) allowing for easy swapping of embedding models, LLM providers, or Vector DBs.

---

## 🚀 Why This Matters

This project serves as a showcase of applying modern Generative AI to solve a real-world problem: information overload in academic settings. It demonstrates an understanding of the end-to-end AI lifecycle, from raw unstructured data processing to architecting scalable semantic search and safe LLM deployment.
