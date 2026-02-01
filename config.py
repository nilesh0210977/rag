"""
Configuration settings for the Hybrid RAG System
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
GRAPH_DIR = DATA_DIR / "knowledge_graph"
CRAWL_DIR = DATA_DIR / "crawled_content"
PDF_DIR = DATA_DIR / "pdf_uploads"
VOICE_DIR = DATA_DIR / "voice_temp"

# Create directories
for dir_path in [DATA_DIR, CHROMA_DIR, GRAPH_DIR, CRAWL_DIR, PDF_DIR, VOICE_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Embedding Model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Chunking Settings
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# Retrieval Settings
TOP_K_DENSE = 10  # Retrieve more candidates for re-ranking
TOP_K_BM25 = 10
TOP_K_GRAPH = 5
HYBRID_WEIGHT_DENSE = 0.45  # Semantic understanding
HYBRID_WEIGHT_BM25 = 0.35   # Exact keyword matching
HYBRID_WEIGHT_GRAPH = 0.20  # Entity relationships

# Advanced Search Settings
USE_RERANKING = True  # Enable cross-encoder re-ranking
RERANK_TOP_K = 20     # How many candidates to re-rank
FINAL_TOP_K = 5       # Final results to return
RRF_K = 60            # Reciprocal Rank Fusion constant (Google uses ~60)
EXACT_MATCH_BOOST = 1.5      # Boost for exact query matches
MULTI_SOURCE_BOOST = 1.2     # Boost when found by multiple retrievers
TITLE_MATCH_BOOST = 1.3      # Boost when query matches document title

# BM25 Tuning (optimized for web content)
BM25_K1 = 1.5  # Term frequency saturation (1.2-2.0)
BM25_B = 0.75  # Length normalization (0.5-0.8)

# LLM Settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", os.getenv("GEMINI_API_KEY", ""))

# Model names
OPENAI_MODEL = "gpt-4o-mini"
GROQ_MODEL = "llama-3.3-70b-versatile"
GEMINI_MODEL = "gemini-1.5-flash"  # Fast, multilingual model

# Voice Settings (Gemini Live)
VOICE_ENABLED = True
VOICE_TTS_LANGUAGE = "en"  # Default TTS language
VOICE_SPEED_FACTOR = 1.0   # Speech speed (0.5-2.0)
VOICE_AUTO_DETECT_LANGUAGE = True  # Auto-detect query language for TTS

# Web Crawling Settings
MAX_CRAWL_DEPTH = 2
MAX_PAGES_PER_SITE = 20
CRAWL_TIMEOUT = 30

# Knowledge Graph Settings
ENTITY_TYPES = ["PERSON", "ORG", "GPE", "PRODUCT", "EVENT", "DATE", "CONCEPT"]
