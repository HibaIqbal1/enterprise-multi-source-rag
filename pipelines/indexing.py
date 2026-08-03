import faiss
from typing import List
from llama_index.core import VectorStoreIndex, StorageContext, Document
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings

# Use a fast local open-source embedding model so no extra API keys are needed
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

class MultiIndexEngine:
    def __init__(self, documents: List[Document]):
        self.documents = documents

    def build_vector_index(self) -> VectorStoreIndex:
        """Builds a FAISS dense vector index for semantic similarity search."""
        # 384 is the embedding dimension for bge-small-en-v1.5
        d = 384 
        faiss_index = faiss.IndexFlatL2(d)
        vector_store = FaissVectorStore(faiss_index=faiss_index)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        vector_index = VectorStoreIndex.from_documents(
            self.documents, 
            storage_context=storage_context
        )
        print("✓ Dense FAISS Vector Index built successfully.")
        return vector_index

    def build_sentence_window_index(self) -> VectorStoreIndex:
        """Builds a Sentence-Window index for high-precision context retrieval."""
        node_parser = SentenceWindowNodeParser.from_defaults(
            window_size=2,
            window_metadata_key="window",
            original_text_metadata_key="original_text"
        )
        nodes = node_parser.get_nodes_from_documents(self.documents)
        window_index = VectorStoreIndex(nodes)
        print("✓ Sentence-Window Index built successfully.")
        return window_index