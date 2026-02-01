"""
BM25 Sparse Retrieval Engine with Enhanced Relevancy
"""
from rank_bm25 import BM25Okapi, BM25Plus
from typing import List, Dict, Any, Optional, Set
import re
import pickle
from pathlib import Path
from collections import Counter
import math
import config


class BM25Retriever:
    """
    Enhanced BM25-based sparse retrieval with:
    - Optimized BM25+ algorithm (better for longer documents)
    - N-gram support for phrase matching
    - Query expansion for synonyms
    - Exact match boosting
    """
    
    # Common synonyms for query expansion
    SYNONYMS = {
        "search": ["find", "lookup", "query", "retrieve"],
        "create": ["make", "build", "generate", "add"],
        "delete": ["remove", "erase", "clear", "drop"],
        "update": ["modify", "change", "edit", "alter"],
        "get": ["fetch", "retrieve", "obtain", "acquire"],
        "show": ["display", "view", "list", "present"],
        "error": ["bug", "issue", "problem", "failure"],
        "install": ["setup", "configure", "deploy"],
        "api": ["endpoint", "interface", "service"],
        "user": ["account", "member", "customer"],
        "data": ["information", "content", "records"],
        "file": ["document", "page", "record"],
    }
    
    def __init__(self, index_path: Optional[str] = None):
        self.documents: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bigram_corpus: List[List[str]] = []  # For phrase matching
        self.bm25: Optional[BM25Plus] = None
        self.bigram_bm25: Optional[BM25Plus] = None
        self.index_path = Path(index_path) if index_path else config.DATA_DIR / "bm25_index.pkl"
        self.idf_cache: Dict[str, float] = {}
        
        # Try to load existing index
        self._load_index()
    
    def _tokenize(self, text: str, include_bigrams: bool = False) -> List[str]:
        """Enhanced tokenization with optional bigrams"""
        # Lowercase and split on non-alphanumeric
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        
        # Extended stopwords
        stopwords = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'to', 'of', 'in', 'for', 'on', 'with',
            'at', 'by', 'from', 'as', 'into', 'through', 'during', 'before', 'after',
            'above', 'below', 'between', 'under', 'again', 'further', 'then', 'once',
            'it', 'its', 'this', 'that', 'these', 'those', 'i', 'we', 'you', 'he',
            'she', 'they', 'what', 'which', 'who', 'when', 'where', 'why', 'how',
            'all', 'each', 'every', 'both', 'few', 'more', 'most', 'other', 'some',
            'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
            'very', 'just', 'and', 'but', 'or', 'because', 'until', 'while',
            'about', 'against', 'any', 'also', 'here', 'there', 'out', 'up', 'down'
        }
        
        # Filter tokens
        tokens = [t for t in tokens if len(t) > 2 and t not in stopwords]
        
        if include_bigrams and len(tokens) >= 2:
            bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
            return tokens + bigrams
        
        return tokens
    
    def _expand_query(self, tokens: List[str]) -> List[str]:
        """Expand query with synonyms for better recall"""
        expanded = list(tokens)
        for token in tokens:
            if token in self.SYNONYMS:
                expanded.extend(self.SYNONYMS[token][:2])  # Add top 2 synonyms
        return expanded
    
    def _get_bigrams(self, tokens: List[str]) -> List[str]:
        """Generate bigrams from tokens"""
        if len(tokens) < 2:
            return []
        return [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> int:
        """Add documents to the BM25 index with bigram support"""
        if not documents:
            return 0
        
        for doc in documents:
            text = doc.get("text", "")
            if text:
                self.documents.append(doc)
                tokens = self._tokenize(text)
                self.tokenized_corpus.append(tokens)
                self.bigram_corpus.append(self._get_bigrams(tokens))
        
        # Rebuild BM25 index with tuned parameters
        if self.tokenized_corpus:
            self.bm25 = BM25Plus(self.tokenized_corpus)
            if self.bigram_corpus:
                self.bigram_bm25 = BM25Plus(self.bigram_corpus)
        
        self._save_index()
        print(f"✅ Added {len(documents)} documents to BM25 index")
        return len(documents)
    
    def _compute_exact_match_boost(self, query: str, text: str) -> float:
        """Compute boost for exact phrase matches (like Google)"""
        query_lower = query.lower()
        text_lower = text.lower()
        
        boost = 1.0
        
        # Check for exact phrase match
        if query_lower in text_lower:
            boost *= config.EXACT_MATCH_BOOST
        
        # Check for all query words present in order
        query_words = query_lower.split()
        if len(query_words) >= 2:
            pattern = r'.*'.join(re.escape(w) for w in query_words)
            if re.search(pattern, text_lower):
                boost *= 1.2
        
        return boost
    
    def _compute_title_boost(self, query: str, metadata: Dict) -> float:
        """Boost documents where query matches title"""
        title = metadata.get("title", "").lower()
        if not title:
            return 1.0
        
        query_lower = query.lower()
        query_words = set(query_lower.split())
        title_words = set(title.split())
        
        # Check word overlap with title
        overlap = len(query_words & title_words)
        if overlap > 0:
            return 1.0 + (overlap / len(query_words)) * (config.TITLE_MATCH_BOOST - 1)
        
        return 1.0
    
    def search(
        self,
        query: str,
        top_k: int = config.TOP_K_BM25,
        use_expansion: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Enhanced BM25 search with query expansion and exact match boosting
        """
        if not self.bm25 or not self.documents:
            return []
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        if not query_tokens:
            return []
        
        # Expand query with synonyms
        if use_expansion:
            query_tokens = self._expand_query(query_tokens)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Add bigram scores for phrase matching
        query_bigrams = self._get_bigrams(self._tokenize(query))
        if query_bigrams and self.bigram_bm25:
            bigram_scores = self.bigram_bm25.get_scores(query_bigrams)
            # Combine scores (bigram match is important for relevancy)
            scores = [s + 0.5 * b for s, b in zip(scores, bigram_scores)]
        
        # Get top candidates (get more for re-ranking)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k * 2]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc = self.documents[idx].copy()
                base_score = float(scores[idx])
                
                # Apply exact match boost
                exact_boost = self._compute_exact_match_boost(query, doc.get("text", ""))
                
                # Apply title boost
                title_boost = self._compute_title_boost(query, doc.get("metadata", {}))
                
                # Final score
                doc["score"] = base_score * exact_boost * title_boost
                doc["exact_match_boost"] = exact_boost
                doc["title_boost"] = title_boost
                results.append(doc)
        
        # Re-sort by boosted scores
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return results[:top_k]
    
    def _save_index(self):
        """Save index to disk"""
        data = {
            "documents": self.documents,
            "tokenized_corpus": self.tokenized_corpus,
            "bigram_corpus": self.bigram_corpus
        }
        with open(self.index_path, 'wb') as f:
            pickle.dump(data, f)
    
    def _load_index(self):
        """Load index from disk"""
        if self.index_path.exists():
            try:
                with open(self.index_path, 'rb') as f:
                    data = pickle.load(f)
                self.documents = data.get("documents", [])
                self.tokenized_corpus = data.get("tokenized_corpus", [])
                self.bigram_corpus = data.get("bigram_corpus", [])
                
                if self.tokenized_corpus:
                    self.bm25 = BM25Plus(self.tokenized_corpus)
                if self.bigram_corpus:
                    self.bigram_bm25 = BM25Plus(self.bigram_corpus)
                    
                print(f"✅ Loaded BM25 index with {len(self.documents)} documents")
            except Exception as e:
                print(f"⚠️ Could not load BM25 index: {e}")
    
    def clear_index(self):
        """Clear the entire index"""
        self.documents = []
        self.tokenized_corpus = []
        self.bigram_corpus = []
        self.bm25 = None
        self.bigram_bm25 = None
        if self.index_path.exists():
            self.index_path.unlink()
        print("🗑️ BM25 index cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics"""
        return {
            "document_count": len(self.documents),
            "index_path": str(self.index_path),
            "has_bigrams": bool(self.bigram_corpus)
        }


# Default BM25 retriever instance
bm25_retriever = BM25Retriever()
