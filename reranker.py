"""
Cross-Encoder Re-ranker for Google-like search relevancy
Uses a cross-encoder model to re-rank candidate results for precise relevancy scoring
"""
from typing import List, Dict, Any, Tuple
import numpy as np
from functools import lru_cache
import config

# Try to import cross-encoder
try:
    from sentence_transformers import CrossEncoder
    HAS_CROSS_ENCODER = True
except ImportError:
    HAS_CROSS_ENCODER = False
    print("⚠️ CrossEncoder not available, using fallback scoring")


class ReRanker:
    """
    Cross-encoder based re-ranker for precise relevancy scoring.
    Cross-encoders are more accurate than bi-encoders for ranking
    because they see query and document together.
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize the re-ranker with a cross-encoder model.
        
        ms-marco models are trained on search relevancy data similar to Google.
        """
        self.model = None
        self.model_name = model_name
        self._initialized = False
        
    def _lazy_init(self):
        """Lazy initialization to avoid loading model until needed"""
        if self._initialized:
            return
            
        if HAS_CROSS_ENCODER and config.USE_RERANKING:
            try:
                print(f"🔄 Loading re-ranker model: {self.model_name}")
                self.model = CrossEncoder(self.model_name, max_length=512)
                print("✅ Re-ranker model loaded!")
                self._initialized = True
            except Exception as e:
                print(f"⚠️ Could not load re-ranker: {e}")
                self._initialized = True
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Re-rank documents using cross-encoder for precise relevancy.
        
        Args:
            query: Search query
            documents: List of candidate documents
            top_k: Number of results to return
            
        Returns:
            Re-ranked list of documents with updated scores
        """
        if not documents:
            return []
            
        top_k = top_k or config.FINAL_TOP_K
        
        self._lazy_init()
        
        if self.model is None:
            # Fallback: use existing scores
            return documents[:top_k]
        
        # Prepare query-document pairs for cross-encoder
        pairs = [(query, doc.get("text", "")[:1000]) for doc in documents]  # Limit text length
        
        try:
            # Get cross-encoder scores
            scores = self.model.predict(pairs)
            
            # Update document scores
            for i, doc in enumerate(documents):
                doc["rerank_score"] = float(scores[i])
                # Combine with original score (weighted)
                original_score = doc.get("score", 0)
                doc["final_score"] = 0.3 * original_score + 0.7 * self._normalize_score(scores[i])
            
            # Sort by final score
            documents.sort(key=lambda x: x.get("final_score", 0), reverse=True)
            
        except Exception as e:
            print(f"⚠️ Re-ranking error: {e}")
            # Fallback to original scores
            documents.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        return documents[:top_k]
    
    def _normalize_score(self, score: float) -> float:
        """Normalize cross-encoder score to 0-1 range using sigmoid"""
        return 1 / (1 + np.exp(-score))
    
    def compute_relevance(self, query: str, text: str) -> float:
        """
        Compute relevance score for a single query-document pair.
        Useful for real-time relevance checking.
        """
        self._lazy_init()
        
        if self.model is None:
            return 0.5  # Neutral score
        
        try:
            score = self.model.predict([(query, text[:1000])])[0]
            return self._normalize_score(score)
        except:
            return 0.5


# Singleton instance
reranker = ReRanker()
