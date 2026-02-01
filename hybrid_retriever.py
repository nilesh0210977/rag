"""
Advanced Hybrid Retriever with Google-like Search Relevancy

Features:
- Reciprocal Rank Fusion (RRF) for optimal result merging
- Cross-encoder re-ranking for precise relevancy
- Query understanding and expansion
- Multi-signal boosting (exact match, title, freshness, authority)
"""
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import re
import math
import config
from vector_store import vector_store
from bm25_retriever import bm25_retriever
from knowledge_graph import knowledge_graph


class HybridRetriever:
    """
    Google-inspired hybrid retriever combining:
    - Dense retrieval (semantic understanding)
    - BM25 (exact keyword matching)
    - Knowledge Graph (entity relationships)
    - Cross-encoder re-ranking (precise relevancy)
    
    Uses Reciprocal Rank Fusion (RRF) for result merging,
    the same technique used by many search engines.
    """
    
    def __init__(
        self,
        dense_weight: float = config.HYBRID_WEIGHT_DENSE,
        bm25_weight: float = config.HYBRID_WEIGHT_BM25,
        graph_weight: float = config.HYBRID_WEIGHT_GRAPH,
        rrf_k: int = config.RRF_K
    ):
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.graph_weight = graph_weight
        self.rrf_k = rrf_k  # RRF constant (Google uses ~60)
        
        # Lazy load re-ranker
        self._reranker = None
        
        # Normalize weights
        total = dense_weight + bm25_weight + graph_weight
        self.dense_weight /= total
        self.bm25_weight /= total
        self.graph_weight /= total
    
    @property
    def reranker(self):
        """Lazy load re-ranker to avoid startup delay"""
        if self._reranker is None:
            try:
                from reranker import reranker
                self._reranker = reranker
            except ImportError:
                self._reranker = None
        return self._reranker
    
    def _compute_rrf_score(self, ranks: Dict[str, int]) -> float:
        """
        Compute Reciprocal Rank Fusion score.
        
        RRF(d) = Σ 1/(k + rank(d))
        
        This is the same fusion method used by many search engines
        because it handles different score scales gracefully.
        """
        score = 0.0
        for source, rank in ranks.items():
            weight = {
                "dense": self.dense_weight,
                "bm25": self.bm25_weight,
                "graph": self.graph_weight
            }.get(source, 0.33)
            
            score += weight * (1.0 / (self.rrf_k + rank))
        
        return score
    
    def _extract_query_intent(self, query: str) -> Dict[str, Any]:
        """Analyze query to understand user intent (like Google)."""
        query_lower = query.lower()
        
        intent = {
            "is_question": any(query_lower.startswith(w) for w in 
                             ["what", "how", "why", "when", "where", "who", "which", "can", "does", "is"]),
            "is_definition": any(w in query_lower for w in ["what is", "define", "meaning of"]),
            "is_howto": any(w in query_lower for w in ["how to", "how do", "steps to", "guide"]),
            "is_comparison": any(w in query_lower for w in ["vs", "versus", "compare", "difference"]),
            "is_list": any(w in query_lower for w in ["list of", "examples of", "types of", "best"]),
            "key_terms": self._extract_key_terms(query),
            "entities": self._extract_entities(query)
        }
        
        return intent
    
    def _extract_key_terms(self, query: str) -> List[str]:
        """Extract important terms from query"""
        stopwords = {
            "what", "how", "why", "when", "where", "who", "which", "can", "does", "is",
            "are", "the", "a", "an", "to", "for", "of", "in", "on", "with", "and", "or"
        }
        words = re.findall(r'\b\w+\b', query.lower())
        return [w for w in words if w not in stopwords and len(w) > 2]
    
    def _extract_entities(self, query: str) -> List[str]:
        """Extract potential entities (capitalized words, quoted phrases)"""
        entities = []
        quoted = re.findall(r'"([^"]+)"', query)
        entities.extend(quoted)
        caps = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', query)
        entities.extend(caps)
        return entities
    
    def _apply_boosting_signals(
        self,
        result: Dict[str, Any],
        query: str,
        intent: Dict[str, Any]
    ) -> float:
        """
        Apply various boosting signals like Google does:
        - Exact match boost
        - Title relevance boost
        - Source authority boost
        - Multi-retriever agreement boost
        """
        boost = 1.0
        text = result.get("text", "").lower()
        metadata = result.get("metadata", {})
        query_lower = query.lower()
        
        # 1. Exact phrase match boost
        if query_lower in text:
            boost *= config.EXACT_MATCH_BOOST
        
        # 2. All key terms present boost
        key_terms = intent.get("key_terms", [])
        if key_terms:
            terms_found = sum(1 for t in key_terms if t in text)
            term_coverage = terms_found / len(key_terms)
            boost *= (1.0 + 0.3 * term_coverage)
        
        # 3. Title match boost
        title = metadata.get("title", "").lower()
        if title:
            title_overlap = sum(1 for t in key_terms if t in title)
            if title_overlap > 0:
                boost *= config.TITLE_MATCH_BOOST
        
        # 4. Multi-source agreement boost
        sources = result.get("sources", [])
        if len(sources) > 1:
            boost *= config.MULTI_SOURCE_BOOST
            if len(sources) >= 3:
                boost *= 1.1
        
        # 5. Source type boost (prefer official docs)
        source_type = metadata.get("source_type", "")
        if source_type == "web":
            url = metadata.get("url", "")
            if any(d in url for d in [".gov", ".edu", ".org", "docs.", "documentation"]):
                boost *= 1.15
        
        # 6. Entity match boost
        entities = intent.get("entities", [])
        for entity in entities:
            if entity.lower() in text:
                boost *= 1.1
                break
        
        return boost
    
    def _get_doc_key(self, doc: Dict) -> str:
        """Generate unique key for document deduplication"""
        text = doc.get("text", "")
        source = doc.get("metadata", {}).get("source", "")
        return f"{text[:150]}|{source}"
    
    def _normalize_scores(self, results: List[Dict], min_score: float = 0.01) -> List[Dict]:
        """Normalize scores to 0-1 range"""
        if not results:
            return results
        
        scores = [r.get("score", 0) for r in results]
        max_score = max(scores) if scores else 1
        min_score_val = min(scores) if scores else 0
        
        score_range = max_score - min_score_val
        if score_range == 0:
            score_range = 1
        
        for r in results:
            r["normalized_score"] = max((r.get("score", 0) - min_score_val) / score_range, min_score)
        
        return results
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        use_dense: bool = True,
        use_bm25: bool = True,
        use_graph: bool = True,
        use_reranking: bool = True,
        dense_k: int = None,
        bm25_k: int = None,
        graph_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Perform Google-like hybrid search with RRF fusion and re-ranking.
        """
        # Analyze query intent
        intent = self._extract_query_intent(query)
        
        # Collect results from all retrievers with rankings
        doc_data: Dict[str, Dict] = defaultdict(lambda: {
            "text": "",
            "metadata": {},
            "ranks": {},
            "scores": {},
            "sources": []
        })
        
        retrieve_k = config.RERANK_TOP_K
        
        # 1. Dense (Semantic) Retrieval
        if use_dense:
            dense_results = vector_store.search(query, top_k=dense_k or retrieve_k)
            for rank, r in enumerate(dense_results, 1):
                key = self._get_doc_key(r)
                doc_data[key]["text"] = r["text"]
                doc_data[key]["metadata"].update(r.get("metadata", {}))
                doc_data[key]["ranks"]["dense"] = rank
                doc_data[key]["scores"]["dense"] = r.get("score", 0)
                if "dense" not in doc_data[key]["sources"]:
                    doc_data[key]["sources"].append("dense")
        
        # 2. BM25 (Keyword) Retrieval
        if use_bm25:
            bm25_results = bm25_retriever.search(query, top_k=bm25_k or retrieve_k)
            for rank, r in enumerate(bm25_results, 1):
                key = self._get_doc_key(r)
                doc_data[key]["text"] = r["text"]
                doc_data[key]["metadata"].update(r.get("metadata", {}))
                doc_data[key]["ranks"]["bm25"] = rank
                doc_data[key]["scores"]["bm25"] = r.get("score", 0)
                if "bm25" not in doc_data[key]["sources"]:
                    doc_data[key]["sources"].append("bm25")
        
        # 3. Knowledge Graph Retrieval
        if use_graph:
            graph_results = knowledge_graph.search(query, top_k=graph_k or retrieve_k)
            for rank, r in enumerate(graph_results, 1):
                key = self._get_doc_key(r)
                doc_data[key]["text"] = r["text"]
                doc_data[key]["metadata"].update(r.get("metadata", {}))
                doc_data[key]["ranks"]["graph"] = rank
                doc_data[key]["scores"]["graph"] = r.get("score", 0)
                if "graph" not in doc_data[key]["sources"]:
                    doc_data[key]["sources"].append("graph")
        
        # 4. Compute RRF scores and apply boosting
        results = []
        for key, data in doc_data.items():
            # Compute RRF fusion score
            rrf_score = self._compute_rrf_score(data["ranks"])
            
            # Apply boosting signals
            boost = self._apply_boosting_signals(
                {"text": data["text"], "metadata": data["metadata"], "sources": data["sources"]},
                query,
                intent
            )
            
            final_score = rrf_score * boost
            
            results.append({
                "text": data["text"],
                "metadata": data["metadata"],
                "score": final_score,
                "rrf_score": rrf_score,
                "boost": boost,
                "sources": data["sources"],
                "individual_scores": data["scores"]
            })
        
        # Sort by score
        results.sort(key=lambda x: x["score"], reverse=True)
        
        # 5. Apply cross-encoder re-ranking for top candidates
        if use_reranking and config.USE_RERANKING and self.reranker:
            candidates = results[:config.RERANK_TOP_K]
            results = self.reranker.rerank(query, candidates, top_k=top_k)
        else:
            results = results[:top_k]
        
        return results
    
    def get_context_for_llm(
        self,
        query: str,
        top_k: int = 5,
        max_tokens: int = 3000
    ) -> str:
        """Get formatted context string for LLM"""
        results = self.search(query, top_k=top_k)
        
        if not results:
            return "No relevant context found in the knowledge base."
        
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(results, 1):
            text = result["text"]
            source_info = ", ".join(result.get("sources", []))
            metadata = result.get("metadata", {})
            
            source_parts = []
            if metadata.get("source"):
                source_parts.append(f"Source: {metadata['source']}")
            if metadata.get("url"):
                source_parts.append(f"URL: {metadata['url']}")
            if metadata.get("title"):
                source_parts.append(f"Title: {metadata['title']}")
            
            source_attr = " | ".join(source_parts) if source_parts else f"Retrieved via: {source_info}"
            
            chunk = f"[Context {i}] ({source_attr})\n{text}\n"
            chunk_tokens = len(chunk.split()) * 1.3
            
            if current_length + chunk_tokens > max_tokens:
                break
            
            context_parts.append(chunk)
            current_length += chunk_tokens
        
        return "\n---\n".join(context_parts)


# Default hybrid retriever instance
hybrid_retriever = HybridRetriever()
