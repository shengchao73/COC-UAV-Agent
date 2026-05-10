import json
import uuid
import time
from pathlib import Path
from ..config import MEMORY_DB_PATH, MEMORY_COLLECTION_NAME

# Optional: Try importing chromadb, fallback to simple JSON store
try:
    import chromadb
    from chromadb.utils import embedding_functions
    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False
    print("Warning: chromadb not found. Please install it using `pip install chromadb`. Falling back to JSON memory.")

class MemorySystem:
    def __init__(self):
        self.db_path = MEMORY_DB_PATH
        self.collection = None
        
        if HAS_CHROMA:
            self.client = chromadb.PersistentClient(path=str(self.db_path))
            # Use default embedding function (all-MiniLM-L6-v2)
            self.emb_fn = embedding_functions.DefaultEmbeddingFunction()
            self.collection = self.client.get_or_create_collection(
                name=MEMORY_COLLECTION_NAME,
                embedding_function=self.emb_fn
            )
        else:
            self.memory_file = self.db_path / "memory.json"
            if not self.memory_file.exists():
                with open(self.memory_file, "w") as f:
                    json.dump([], f)

    def add_memory(self, text, image_path=None, metadata=None):
        """
        Stores a memory (text description + optional image reference).
        """
        mem_id = str(uuid.uuid4())
        meta = metadata or {}
        meta["timestamp"] = time.time()
        
        # Ensure all metadata values are primitive types for Chroma
        # ChromaDB metadata values must be str, int, float, or bool
        # Convert any list/dict in meta to string
        clean_meta = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                clean_meta[k] = v
            else:
                clean_meta[k] = str(v)
        
        if image_path:
            clean_meta["image_path"] = str(image_path)
            
        if HAS_CHROMA:
            self.collection.add(
                documents=[text],
                metadatas=[clean_meta],
                ids=[mem_id]
            )
        else:
            # Simple JSON append
            with open(self.memory_file, "r") as f:
                data = json.load(f)
            data.append({
                "id": mem_id,
                "text": text,
                "metadata": clean_meta
            })
            with open(self.memory_file, "w") as f:
                json.dump(data, f)
                
        return mem_id

    def query_memory(self, query_text, k=1):
        """
        Retrieves top-k relevant memories.
        Returns: List of {"text": str, "metadata": dict, "distance": float}
        """
        if HAS_CHROMA:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=k
            )
            # Format output
            output = []
            if results["ids"]:
                for i in range(len(results["ids"][0])):
                    output.append({
                        "id": results["ids"][0][i],
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "distance": results["distances"][0][i] if results["distances"] else 0.0
                    })
            return output
        else:
            # Simple keyword matching fallback
            with open(self.memory_file, "r") as f:
                data = json.load(f)
            
            # Very basic scoring: count overlapping words
            scored = []
            q_words = set(query_text.lower().split())
            for item in data:
                score = len(set(item["text"].lower().split()) & q_words)
                if score > 0:
                    scored.append(item)
            
            # Sort by score desc
            scored.sort(key=lambda x: len(set(x["text"].lower().split()) & q_words), reverse=True)
            return scored[:k]

if __name__ == "__main__":
    mem = MemorySystem()
    mem.add_memory("I saw a red car near the park.", metadata={"type": "object"})
    print(mem.query_memory("red car"))
