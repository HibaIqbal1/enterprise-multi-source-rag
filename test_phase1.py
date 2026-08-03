from dotenv import load_dotenv
from ingestion.pipeline import UnifiedIngestionPipeline

load_dotenv()

if __name__ == "__main__":
    pipeline = UnifiedIngestionPipeline(
        pdf_path="data/sample.pdf",
        csv_path="data/sample.csv",
        web_url="https://docs.python.org/3/"
    )
    
    documents = pipeline.run()
    
    if documents:
        print("\n--- Sample Ingested Document Metadata ---")
        print(documents[0].metadata)