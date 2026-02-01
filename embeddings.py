"""
Dense Embeddings using Sentence Transformers
"""
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
import config


class EmbeddingEngine:
    """
    Handles dense embeddings using sentence-transformers
    """
    
    _instance = None
    _model = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if EmbeddingEngine._model is None:
            print(f"🔄 Loading embedding model: {config.EMBEDDING_MODEL}")
            EmbeddingEngine._model = SentenceTransformer(config.EMBEDDING_MODEL)
            print("✅ Embedding model loaded successfully!")
    
    @property
    def model(self) -> SentenceTransformer:
        return EmbeddingEngine._model
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for text(s)
        
        Args:
            texts: Single text or list of texts
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 10
        )
        
        return embeddings
    
    def similarity(self, query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity between query and documents
        """
        # Normalize if not already
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        doc_norms = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
        
        similarities = np.dot(doc_norms, query_norm)
        return similarities


# Singleton instance
embedding_engine = EmbeddingEngine()
