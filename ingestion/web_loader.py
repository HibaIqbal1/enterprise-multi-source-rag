import requests
from bs4 import BeautifulSoup
from typing import List
from llama_index.core import Document

class WebIngestionLoader:
    def __init__(self, url: str):
        self.url = url

    def load(self) -> List[Document]:
        # Fetch web page text cleanly
        response = requests.get(self.url, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Strip script and style tags to extract clean text
        for script in soup(["script", "style"]):
            script.extract()
            
        text = soup.get_text(separator="\n", strip=True)
        
        doc = Document(
            text=text,
            metadata={
                "source_type": "Web",
                "url": self.url
            }
        )
        return [doc]