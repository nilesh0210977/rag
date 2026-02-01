"""
ChromaDB Vector Store for Dense Retrieval
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import uuid
import config
from embeddings import embedding_engine


class VectorStore:
    """
    ChromaDB-based vector store for dense retrieval
    """
    
    def __init__(self, collection_name: str = "rag_documents"):
        self.client = chromadb.PersistentClient(
            path=str(config.CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection_name = collection_name
        self.collection = self._get_or_create_collection()
    
    def _get_or_create_collection(self):
        """Get or create a collection"""
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 100
    ) -> int:
        """
        Add documents to the vector store
        
        Args:
            documents: List of document dicts with 'text' and optional 'metadata'
            batch_size: Batch size for insertion
            
        Returns:
            Number of documents added
        """
        if not documents:
            return 0
        
        total_added = 0
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            texts = [doc["text"] for doc in batch]
            ids = [doc.get("id", str(uuid.uuid4())) for doc in batch]
            metadatas = [doc.get("metadata", {}) for doc in batch]
            
            # Ensure metadata values are strings, ints, floats, or bools
            for meta in metadatas:
                for key, value in list(meta.items()):
                    if isinstance(value, (list, dict)):
                        meta[key] = str(value)
            
            # Generate embeddings
            embeddings = embedding_engine.embed(texts).tolist()
            
            # Add to collection
            self.collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas
            )
            
            total_added += len(batch)
        
        print(f"✅ Added {total_added} documents to vector store")
        return total_added
    
    def search(
        self,
        query: str,
        top_k: int = config.TOP_K_DENSE,
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents
        
        Args:
            query: Search query
            top_k: Number of results
            filter_metadata: Optional metadata filter
            
        Returns:
            List of results with text, metadata, and similarity score
        """
        # embed() returns shape (1, 384), we need just the first embedding as a list
        query_embedding = embedding_engine.embed(query)[0].tolist()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata
        )
        
        documents = []
        if results and results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                documents.append({
                    "text": doc,
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "score": 1 - (results['distances'][0][i] if results['distances'] else 0),  # Convert distance to similarity
                    "id": results['ids'][0][i] if results['ids'] else None
                })
        
        return documents
    
    def delete_collection(self):
        """Delete the entire collection"""
        self.client.delete_collection(self.collection_name)
        self.collection = self._get_or_create_collection()
        print(f"🗑️ Collection '{self.collection_name}' deleted and recreated")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        return {
            "collection_name": self.collection_name,
            "document_count": self.collection.count()
        }


# Default vector store instance
vector_store = VectorStore()
