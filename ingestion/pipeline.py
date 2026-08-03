import os
import pandas as pd
from llama_index.core import Document
from llama_index.readers.file import PDFReader

class UnifiedIngestionPipeline:
    def __init__(self, pdf_path=None, csv_path=None, web_url=None):
        self.pdf_path = pdf_path
        self.csv_path = csv_path
        self.web_url = web_url

    def run(self):
        documents = []

        # 1. Parse CSV (Clean format filtering out empty nan fields)
        if self.csv_path and os.path.exists(self.csv_path):
            try:
                df = pd.read_csv(self.csv_path)
                for _, row in df.iterrows():
                    cleaned_data = []
                    for col, val in row.items():
                        if pd.notna(val) and col not in ["Is Required", "Required By Date", "Required Requestor Email"]:
                            cleaned_data.append(f"{col}: {val}")
                    
                    text_block = " | ".join(cleaned_data)
                    documents.append(
                        Document(
                            text=text_block,
                            extra_info={"source_type": "CSV", "file_name": os.path.basename(self.csv_path)}
                        )
                    )
            except Exception as e:
                print(f"Error parsing CSV: {e}")

        # 2. Parse PDF
        if self.pdf_path and os.path.exists(self.pdf_path):
            try:
                pdf_docs = PDFReader().load_data(file=self.pdf_path)
                for doc in pdf_docs:
                    if doc.text.strip():
                        doc.extra_info = {"source_type": "PDF", "file_name": os.path.basename(self.pdf_path)}
                        documents.append(doc)
            except Exception as e:
                print(f"Error parsing PDF: {e}")

        return documents