"""
Main RAG Engine - Orchestrates all components
"""
from typing import List, Dict, Any, Optional, Generator, Tuple
import uuid
from pathlib import Path

import config
from chunker import chunker
from vector_store import vector_store
from bm25_retriever import bm25_retriever
from knowledge_graph import knowledge_graph
from hybrid_retriever import hybrid_retriever
from web_crawler import crawl_website
from pdf_processor import pdf_processor
from llm_integration import get_llm, RAG_SYSTEM_PROMPT, create_rag_prompt


class RAGEngine:
    """
    Main RAG Engine that orchestrates:
    - Document ingestion (web crawling, PDF upload)
    - Multi-method retrieval (Dense, BM25, Knowledge Graph)
    - LLM-powered response generation
    """
    
    def __init__(self, llm_provider: str = None):
        self.llm = None
        self.llm_provider = llm_provider
        self._init_llm()
    
    def _init_llm(self):
        """Initialize LLM (lazy loading)"""
        try:
            self.llm = get_llm(self.llm_provider)
            print(f"✅ LLM initialized: {self.llm_provider or config.LLM_PROVIDER}")
        except Exception as e:
            print(f"⚠️ LLM initialization failed: {e}")
            print("   RAG will work for retrieval but not generation")
    
    def ingest_text(
        self,
        text: str,
        source: str = "manual",
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Ingest plain text into the RAG system
        
        Args:
            text: Text to ingest
            source: Source identifier
            metadata: Additional metadata
            
        Returns:
            Ingestion statistics
        """
        base_metadata = {
            "source": source,
            "source_type": "text"
        }
        if metadata:
            base_metadata.update(metadata)
        
        # Chunk the text
        chunks = chunker.chunk_text(text, metadata=base_metadata)
        
        if not chunks:
            return {"status": "error", "message": "No content to ingest"}
        
        # Prepare documents for storage
        documents = []
        for chunk in chunks:
            doc_id = str(uuid.uuid4())
            doc = {
                "id": doc_id,
                "text": chunk["text"],
                "metadata": chunk.get("metadata", base_metadata)
            }
            documents.append(doc)
            
            # Add to knowledge graph
            knowledge_graph.add_document(
                chunk["text"],
                metadata=doc["metadata"],
                chunk_id=doc_id
            )
        
        # Add to vector store
        vector_store.add_documents(documents)
        
        # Add to BM25 index
        bm25_retriever.add_documents(documents)
        
        return {
            "status": "success",
            "chunks_created": len(chunks),
            "source": source
        }
    
    def ingest_url(
        self,
        url: str,
        max_depth: int = 2,
        max_pages: int = 20
    ) -> Dict[str, Any]:
        """
        Crawl and ingest content from a URL
        
        Args:
            url: Starting URL to crawl
            max_depth: Maximum crawl depth
            max_pages: Maximum pages to crawl
            
        Returns:
            Ingestion statistics
        """
        print(f"🌐 Starting web crawl: {url}")
        
        # Crawl the website
        crawled_pages = crawl_website(url, max_depth=max_depth, max_pages=max_pages)
        
        if not crawled_pages:
            return {"status": "error", "message": "No content crawled from URL"}
        
        total_chunks = 0
        for page in crawled_pages:
            text = page.get("text", "")
            if not text:
                continue
            
            metadata = {
                "source": url,
                "source_type": "web",
                "url": page.get("url", url),
                "title": page.get("title", "")
            }
            
            result = self.ingest_text(text, source=page.get("url", url), metadata=metadata)
            total_chunks += result.get("chunks_created", 0)
        
        return {
            "status": "success",
            "pages_crawled": len(crawled_pages),
            "chunks_created": total_chunks,
            "source_url": url
        }
    
    def ingest_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Process and ingest a PDF file
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Ingestion statistics
        """
        print(f"📄 Processing PDF: {file_path}")
        
        try:
            # Extract text from PDF
            pdf_data = pdf_processor.process_uploaded_file(file_path)
            
            text = pdf_data.get("full_text", "")
            if not text:
                return {"status": "error", "message": "No text extracted from PDF"}
            
            metadata = {
                "source": pdf_data.get("filename", "uploaded.pdf"),
                "source_type": "pdf",
                "title": pdf_data.get("title", ""),
                "author": pdf_data.get("author", ""),
                "page_count": pdf_data.get("page_count", 0)
            }
            
            result = self.ingest_text(text, source=pdf_data.get("filename", "pdf"), metadata=metadata)
            
            return {
                "status": "success",
                "filename": pdf_data.get("filename"),
                "pages": pdf_data.get("page_count", 0),
                "chunks_created": result.get("chunks_created", 0)
            }
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def query(
        self,
        question: str,
        top_k: int = 5,
        use_dense: bool = True,
        use_bm25: bool = True,
        use_graph: bool = True
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Query the RAG system
        
        Args:
            question: User's question
            top_k: Number of context chunks to retrieve
            use_dense: Use dense retrieval
            use_bm25: Use BM25 retrieval
            use_graph: Use knowledge graph retrieval
            
        Returns:
            Tuple of (response, sources)
        """
        # Retrieve relevant context
        context = hybrid_retriever.get_context_for_llm(
            question,
            top_k=top_k
        )
        
        # Get raw results for source attribution
        sources = hybrid_retriever.search(question, top_k=top_k)
        
        # Generate response
        if self.llm:
            prompt = create_rag_prompt(question, context)
            try:
                response = self.llm.generate(prompt, system_prompt=RAG_SYSTEM_PROMPT)
            except Exception as e:
                response = f"Error generating response: {e}\n\nRetrieved Context:\n{context}"
        else:
            response = f"LLM not configured. Retrieved Context:\n\n{context}"
        
        return response, sources
    
    def query_stream(
        self,
        question: str,
        top_k: int = 5
    ) -> Generator[Tuple[str, Optional[List[Dict]]], None, None]:
        """
        Stream query response
        
        Yields:
            Tuple of (partial_response, sources_when_complete)
        """
        # Retrieve relevant context
        context = hybrid_retriever.get_context_for_llm(question, top_k=top_k)
        sources = hybrid_retriever.search(question, top_k=top_k)
        
        if self.llm:
            prompt = create_rag_prompt(question, context)
            try:
                accumulated = ""
                for chunk in self.llm.generate_stream(prompt, system_prompt=RAG_SYSTEM_PROMPT):
                    accumulated += chunk
                    yield accumulated, None
                # Final yield with sources
                yield accumulated, sources
            except Exception as e:
                yield f"Error: {e}\n\nContext:\n{context}", sources
        else:
            yield f"LLM not configured.\n\nContext:\n{context}", sources
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        return {
            "vector_store": vector_store.get_stats(),
            "bm25_index": bm25_retriever.get_stats(),
            "knowledge_graph": knowledge_graph.get_stats(),
            "llm_provider": self.llm_provider or config.LLM_PROVIDER
        }
    
    def clear_all_data(self):
        """Clear all stored data"""
        vector_store.delete_collection()
        bm25_retriever.clear_index()
        knowledge_graph.clear_graph()
        print("🗑️ All data cleared")


# Default RAG engine instance
rag_engine = RAGEngine()
