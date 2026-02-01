"""
Knowledge Graph for Entity-based Retrieval
Uses NetworkX for graph storage and querying
"""
import networkx as nx
from typing import List, Dict, Any, Tuple, Optional
import re
import pickle
from pathlib import Path
from collections import defaultdict
import config


class KnowledgeGraph:
    """
    Knowledge Graph using NetworkX for entity extraction and relationship-based retrieval
    """
    
    def __init__(self, graph_path: Optional[str] = None):
        self.graph = nx.DiGraph()
        self.entity_to_chunks: Dict[str, List[Dict]] = defaultdict(list)
        self.graph_path = Path(graph_path) if graph_path else config.GRAPH_DIR / "knowledge_graph.pkl"
        
        # Simple entity patterns (without spaCy dependency for lighter setup)
        self.entity_patterns = {
            "EMAIL": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "URL": r'https?://[^\s]+',
            "DATE": r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',
            "MONEY": r'\$[\d,]+(?:\.\d{2})?|\b\d+(?:,\d{3})*(?:\.\d{2})?\s*(?:dollars?|USD|EUR|GBP)\b',
            "PERCENT": r'\b\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?\s*percent\b',
            "PHONE": r'\b(?:\+\d{1,2}\s?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b',
        }
        
        # Load existing graph
        self._load_graph()
    
    def _extract_entities(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract entities from text using patterns and capitalized phrases
        
        Returns:
            List of (entity_text, entity_type) tuples
        """
        entities = []
        
        # Extract pattern-based entities
        for entity_type, pattern in self.entity_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append((match, entity_type))
        
        # Extract capitalized phrases (likely named entities)
        # Match 1-4 consecutive capitalized words
        cap_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b'
        cap_matches = re.findall(cap_pattern, text)
        for match in cap_matches:
            # Filter out common words that start sentences
            common_starters = {'The', 'This', 'That', 'These', 'Those', 'It', 'We', 'I', 'You', 'He', 'She', 'They'}
            if match not in common_starters and len(match) > 2:
                entities.append((match, "ENTITY"))
        
        # Extract technical terms (ALL CAPS)
        tech_pattern = r'\b[A-Z]{2,}(?:\s+[A-Z]{2,}){0,2}\b'
        tech_matches = re.findall(tech_pattern, text)
        for match in tech_matches:
            if len(match) > 2:
                entities.append((match, "TECH_TERM"))
        
        # Deduplicate while preserving order
        seen = set()
        unique_entities = []
        for entity in entities:
            if entity[0].lower() not in seen:
                seen.add(entity[0].lower())
                unique_entities.append(entity)
        
        return unique_entities
    
    def _extract_relationships(self, text: str, entities: List[Tuple[str, str]]) -> List[Tuple[str, str, str]]:
        """
        Extract simple relationships between entities based on co-occurrence
        
        Returns:
            List of (entity1, relationship, entity2) tuples
        """
        relationships = []
        entity_texts = [e[0] for e in entities]
        
        # Find sentences
        sentences = re.split(r'[.!?]', text)
        
        for sentence in sentences:
            # Find entities in this sentence
            sentence_entities = [e for e in entity_texts if e.lower() in sentence.lower()]
            
            # Create co-occurrence relationships
            for i, e1 in enumerate(sentence_entities):
                for e2 in sentence_entities[i+1:]:
                    # Determine relationship type based on context
                    relationship = "related_to"
                    
                    # Check for specific relationship keywords
                    if re.search(rf'{re.escape(e1)}.*(?:is|are|was|were)\s+(?:a|an|the)?\s*{re.escape(e2)}', sentence, re.IGNORECASE):
                        relationship = "is_a"
                    elif re.search(rf'{re.escape(e1)}.*(?:has|have|had)\s+{re.escape(e2)}', sentence, re.IGNORECASE):
                        relationship = "has"
                    elif re.search(rf'{re.escape(e1)}.*(?:created?|built?|made?)\s+{re.escape(e2)}', sentence, re.IGNORECASE):
                        relationship = "created"
                    elif re.search(rf'{re.escape(e1)}.*(?:uses?|using)\s+{re.escape(e2)}', sentence, re.IGNORECASE):
                        relationship = "uses"
                    elif re.search(rf'{re.escape(e1)}.*(?:works?\s+(?:at|for))\s+{re.escape(e2)}', sentence, re.IGNORECASE):
                        relationship = "works_at"
                    elif re.search(rf'{re.escape(e1)}.*(?:part\s+of|belongs?\s+to)\s+{re.escape(e2)}', sentence, re.IGNORECASE):
                        relationship = "part_of"
                    
                    relationships.append((e1, relationship, e2))
        
        return relationships
    
    def add_document(self, text: str, metadata: Dict[str, Any] = None, chunk_id: str = None) -> Dict[str, Any]:
        """
        Process a document and add its entities/relationships to the graph
        
        Args:
            text: Document text
            metadata: Optional metadata
            chunk_id: Optional chunk identifier
            
        Returns:
            Dict with extraction statistics
        """
        # Extract entities
        entities = self._extract_entities(text)
        
        # Extract relationships
        relationships = self._extract_relationships(text, entities)
        
        # Add entities as nodes
        for entity_text, entity_type in entities:
            entity_key = entity_text.lower()
            
            if not self.graph.has_node(entity_key):
                self.graph.add_node(entity_key, label=entity_text, type=entity_type, count=0)
            
            # Increment count
            self.graph.nodes[entity_key]['count'] += 1
            
            # Link entity to chunk
            self.entity_to_chunks[entity_key].append({
                "text": text,
                "metadata": metadata or {},
                "chunk_id": chunk_id
            })
        
        # Add relationships as edges
        for e1, rel, e2 in relationships:
            e1_key = e1.lower()
            e2_key = e2.lower()
            
            if self.graph.has_node(e1_key) and self.graph.has_node(e2_key):
                if self.graph.has_edge(e1_key, e2_key):
                    self.graph[e1_key][e2_key]['weight'] += 1
                else:
                    self.graph.add_edge(e1_key, e2_key, relationship=rel, weight=1)
        
        self._save_graph()
        
        return {
            "entities_found": len(entities),
            "relationships_found": len(relationships)
        }
    
    def search(self, query: str, top_k: int = config.TOP_K_GRAPH) -> List[Dict[str, Any]]:
        """
        Search the knowledge graph for relevant chunks
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of relevant chunks with scores
        """
        # Extract entities from query
        query_entities = self._extract_entities(query)
        query_entity_keys = [e[0].lower() for e in query_entities]
        
        # Also try to find partial matches in graph
        matched_nodes = set()
        for qe in query_entity_keys:
            if qe in self.graph:
                matched_nodes.add(qe)
        
        # Also search for query terms in node labels
        query_terms = set(re.findall(r'\b\w{3,}\b', query.lower()))
        for node in self.graph.nodes():
            if any(term in node for term in query_terms):
                matched_nodes.add(node)
        
        if not matched_nodes:
            return []
        
        # Score chunks based on entity relevance and graph connections
        chunk_scores: Dict[str, Dict] = {}
        
        for node in matched_nodes:
            # Get chunks associated with this entity
            for chunk in self.entity_to_chunks.get(node, []):
                chunk_key = chunk.get("chunk_id") or hash(chunk["text"][:100])
                
                if chunk_key not in chunk_scores:
                    chunk_scores[chunk_key] = {
                        "text": chunk["text"],
                        "metadata": chunk["metadata"],
                        "score": 0,
                        "matched_entities": []
                    }
                
                # Add score for direct match
                chunk_scores[chunk_key]["score"] += self.graph.nodes[node].get('count', 1)
                chunk_scores[chunk_key]["matched_entities"].append(node)
                
                # Add bonus for connected entities
                for neighbor in self.graph.neighbors(node):
                    if neighbor in query_entity_keys:
                        chunk_scores[chunk_key]["score"] += 0.5
        
        # Sort by score and return top-k
        sorted_chunks = sorted(chunk_scores.values(), key=lambda x: x["score"], reverse=True)
        return sorted_chunks[:top_k]
    
    def get_entity_context(self, entity: str) -> Dict[str, Any]:
        """
        Get context about an entity from the graph
        """
        entity_key = entity.lower()
        
        if entity_key not in self.graph:
            return {"found": False}
        
        node_data = self.graph.nodes[entity_key]
        neighbors = list(self.graph.neighbors(entity_key))
        predecessors = list(self.graph.predecessors(entity_key))
        
        relationships = []
        for neighbor in neighbors:
            edge_data = self.graph[entity_key][neighbor]
            relationships.append({
                "target": neighbor,
                "relationship": edge_data.get("relationship", "related_to"),
                "weight": edge_data.get("weight", 1)
            })
        
        return {
            "found": True,
            "label": node_data.get("label", entity),
            "type": node_data.get("type", "UNKNOWN"),
            "mention_count": node_data.get("count", 0),
            "related_entities": relationships,
            "referenced_by": predecessors
        }
    
    def _save_graph(self):
        """Save graph to disk"""
        data = {
            "graph": self.graph,
            "entity_to_chunks": dict(self.entity_to_chunks)
        }
        with open(self.graph_path, 'wb') as f:
            pickle.dump(data, f)
    
    def _load_graph(self):
        """Load graph from disk"""
        if self.graph_path.exists():
            try:
                with open(self.graph_path, 'rb') as f:
                    data = pickle.load(f)
                self.graph = data.get("graph", nx.DiGraph())
                self.entity_to_chunks = defaultdict(list, data.get("entity_to_chunks", {}))
                print(f"✅ Loaded knowledge graph with {self.graph.number_of_nodes()} entities")
            except Exception as e:
                print(f"⚠️ Could not load knowledge graph: {e}")
    
    def clear_graph(self):
        """Clear the entire graph"""
        self.graph = nx.DiGraph()
        self.entity_to_chunks = defaultdict(list)
        if self.graph_path.exists():
            self.graph_path.unlink()
        print("🗑️ Knowledge graph cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get graph statistics"""
        return {
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "graph_path": str(self.graph_path)
        }


# Default knowledge graph instance
knowledge_graph = KnowledgeGraph()
