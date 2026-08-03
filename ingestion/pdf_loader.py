import os
from typing import List
from llama_index.core import Document
from llama_index.readers.file import PDFReader

class PDFIngestionLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> List[Document]:
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"PDF file not found at: {self.file_path}")
            
        reader = PDFReader()
        docs = reader.load_data(file=self.file_path)
        
        for doc in docs:
            doc.metadata["source_type"] = "PDF"
            doc.metadata["file_name"] = os.path.basename(self.file_path)
            
        return docs