from dotenv import load_dotenv
from ingestion.pipeline import UnifiedIngestionPipeline
from pipelines.indexing import MultiIndexEngine

load_dotenv()

if __name__ == "__main__":
    print("--- 1. Running Data Ingestion ---")
    pipeline = UnifiedIngestionPipeline(
        pdf_path="data/sample.pdf",
        csv_path="data/sample.csv",
        web_url="https://docs.python.org/3/"
    )
    documents = pipeline.run()

    print("\n--- 2. Building Multi-Index Layers ---")
    indexer = MultiIndexEngine(documents)
    
    # Build Dense FAISS Vector Index
    vector_index = indexer.build_vector_index()
    
    # Build Sentence-Window Index
    window_index = indexer.build_sentence_window_index()

    print("\n--- 3. Testing Semantic Retrieval ---")
    retriever = vector_index.as_retriever(similarity_top_k=2)
    results = retriever.retrieve("What is python?")
    
    print(f"Retrieved {len(results)} relevant nodes from FAISS Vector Index:")
    for idx, node in enumerate(results, 1):
        print(f"\n[Node {idx}] (Source: {node.metadata.get('source_type')})")
        print(f"Text Snippet: {node.text[:120]}...")