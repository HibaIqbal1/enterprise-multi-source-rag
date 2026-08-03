import os
import pandas as pd
from typing import List
from llama_index.core import Document

class CSVIngestionLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> List[Document]:
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"CSV file not found at: {self.file_path}")
            
        df = pd.read_csv(self.file_path)
        documents = []
        
        for idx, row in df.iterrows():
            row_str = ", ".join([f"{col}: {val}" for col, val in row.items()])
            doc = Document(
                text=row_str,
                metadata={
                    "source_type": "CSV",
                    "file_name": os.path.basename(self.file_path),
                    "row_index": idx
                }
            )
            documents.append(doc)
            
        return documents