# 🧠 Hybrid RAG System

A sophisticated Retrieval-Augmented Generation (RAG) system that combines multiple retrieval methods for superior accuracy and relevance.

## ✨ Features

### 🔍 Triple Retrieval System
- **Dense Retrieval**: Semantic search using sentence-transformers embeddings with ChromaDB
- **BM25 Retrieval**: Keyword-based sparse retrieval for exact matching
- **Knowledge Graph**: Entity and relationship-based retrieval using NetworkX

### 📚 Multiple Data Sources
- **Web Crawling**: Automatically crawl and index websites
- **PDF Upload**: Extract and process PDF documents
- **Direct Text**: Paste text directly into the knowledge base

### 🎨 Modern UI
- Beautiful, responsive Gradio interface
- Dark theme with aesthetic gradients
- Real-time chat with streaming responses
- Source attribution for transparency

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Gradio UI (app.py)                      │
├─────────────────────────────────────────────────────────────┤
│                    RAG Engine (rag_engine.py)                │
├───────────────┬────────────────────┬────────────────────────┤
│  Web Crawler  │   PDF Processor    │     Text Chunker       │
│ (web_crawler) │  (pdf_processor)   │     (chunker.py)       │
├───────────────┴────────────────────┴────────────────────────┤
│                  Hybrid Retriever (hybrid_retriever.py)      │
├─────────────────┬─────────────────┬─────────────────────────┤
│  Vector Store   │  BM25 Retriever │   Knowledge Graph       │
│  (ChromaDB)     │  (rank_bm25)    │   (NetworkX)            │
├─────────────────┴─────────────────┴─────────────────────────┤
│                   LLM Integration (OpenAI/Groq)              │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run the Application

```bash
python app.py
```

Visit `http://localhost:7860` in your browser.

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Retrieval Settings
TOP_K_DENSE = 5        # Results from dense retrieval
TOP_K_BM25 = 5         # Results from BM25
TOP_K_GRAPH = 3        # Results from knowledge graph

# Hybrid Weights
HYBRID_WEIGHT_DENSE = 0.4  # Weight for dense retrieval
HYBRID_WEIGHT_BM25 = 0.3   # Weight for BM25
HYBRID_WEIGHT_GRAPH = 0.3  # Weight for knowledge graph

# Chunking
CHUNK_SIZE = 512       # Tokens per chunk
CHUNK_OVERLAP = 50     # Overlap between chunks
```

## 📦 Project Structure

```
RAG1/
├── app.py                 # Gradio UI application
├── rag_engine.py          # Main RAG orchestrator
├── config.py              # Configuration settings
├── embeddings.py          # Sentence-transformer embeddings
├── vector_store.py        # ChromaDB vector storage
├── bm25_retriever.py      # BM25 sparse retrieval
├── knowledge_graph.py     # NetworkX knowledge graph
├── hybrid_retriever.py    # Combined retrieval
├── web_crawler.py         # Website crawling
├── pdf_processor.py       # PDF extraction
├── chunker.py             # Text chunking
├── llm_integration.py     # OpenAI/Groq integration
├── requirements.txt       # Dependencies
├── .env.example           # Environment template
└── data/                  # Data storage
    ├── chroma_db/         # Vector embeddings
    ├── knowledge_graph/   # Graph data
    ├── crawled_content/   # Cached web pages
    └── pdf_uploads/       # Uploaded PDFs
```

## 🔧 Components

### Embedding Engine (`embeddings.py`)
Uses `sentence-transformers/all-MiniLM-L6-v2` for fast, high-quality embeddings:
- 384-dimensional vectors
- Normalized embeddings for cosine similarity
- Singleton pattern for efficiency

### Vector Store (`vector_store.py`)
ChromaDB-powered dense retrieval:
- Persistent storage
- HNSW indexing for fast search
- Metadata filtering support

### BM25 Retriever (`bm25_retriever.py`)
Classic keyword-based retrieval:
- Stopword removal
- TF-IDF weighting
- Complementary to semantic search

### Knowledge Graph (`knowledge_graph.py`)
Entity and relationship extraction:
- Pattern-based entity recognition
- Co-occurrence relationship detection
- Graph-based context retrieval

### Hybrid Retriever (`hybrid_retriever.py`)
Intelligent result fusion:
- Configurable weights per method
- Score normalization
- Multi-source boost

## 🌐 Web Crawling

The crawler supports:
- Async crawling for speed
- Depth-limited traversal
- Content cleaning (removes nav, footer, ads)
- Result caching

## 📄 PDF Processing

Uses PyMuPDF for extraction:
- Text extraction with formatting
- Metadata preservation
- Page-level granularity

## 🤖 LLM Integration

Supports multiple providers:
- **OpenAI**: GPT-4o-mini (default)
- **Groq**: Llama 3.3 70B (fast inference)

Switch providers via `.env`:
```
LLM_PROVIDER=groq  # or openai
```

## 🎯 Usage Examples

### Add a Website
```python
from rag_engine import rag_engine

result = rag_engine.ingest_url("https://docs.python.org", max_depth=2, max_pages=20)
print(f"Crawled {result['pages_crawled']} pages")
```

### Upload a PDF
```python
result = rag_engine.ingest_pdf("/path/to/document.pdf")
print(f"Created {result['chunks_created']} chunks")
```

### Query the System
```python
response, sources = rag_engine.query("What is Python used for?")
print(response)
```

## 📊 Statistics

View system statistics in the UI or programmatically:
```python
stats = rag_engine.get_stats()
print(f"Documents: {stats['vector_store']['document_count']}")
print(f"Entities: {stats['knowledge_graph']['node_count']}")
```

## 🔒 Security Notes

- API keys stored in `.env` (never commit!)
- PDF files processed locally
- Web crawling respects robots.txt (manual check)

## 🐛 Troubleshooting

### "crawl4ai not installed"
```bash
pip install crawl4ai
# Or the system will use basic HTTP crawling
```

### "LLM initialization failed"
Check your API keys in `.env` file.

### Slow embedding generation
First run downloads the model (~90MB). Subsequent runs use cached model.

## 📝 License

MIT License - feel free to use and modify!

## 🙏 Acknowledgments

- [sentence-transformers](https://www.sbert.net/)
- [ChromaDB](https://www.trychroma.com/)
- [Gradio](https://www.gradio.app/)
- [crawl4ai](https://github.com/unclecode/crawl4ai)
