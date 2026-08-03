import os
from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.llms.openrouter import OpenRouter

load_dotenv()

class EnterpriseQueryEngine:
    def __init__(self, vector_index: VectorStoreIndex):
        self.vector_index = vector_index
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

        if api_key:
            llm_instance = OpenRouter(
                api_key=api_key,
                model="meta-llama/llama-3-8b-instruct:free",
                max_tokens=512
            )
            Settings.llm = llm_instance
            self.engine = self.vector_index.as_query_engine(
                llm=llm_instance,
                similarity_top_k=3
            )
            self.use_llm = True
        else:
            self.retriever = self.vector_index.as_retriever(similarity_top_k=3)
            self.use_llm = False

    def query(self, user_query: str):
        if self.use_llm:
            try:
                response = self.engine.query(user_query)
                citations = []
                for node in response.source_nodes:
                    citations.append({
                        "text": node.node.text,
                        "source_type": node.node.metadata.get("source_type", "Unknown"),
                        "file_name": node.node.metadata.get("file_name", node.node.metadata.get("url", "N/A")),
                        "score": getattr(node, "score", 0.0)
                    })
                return {
                    "answer": str(response),
                    "citations": citations
                }
            except Exception as e:
                return {
                    "answer": f"⚠️ LLM Generation Error: {str(e)}",
                    "citations": []
                }
        else:
            nodes = self.retriever.retrieve(user_query)
            results = []
            for node in nodes:
                results.append({
                    "text": node.node.text,
                    "source_type": node.node.metadata.get("source_type", "Unknown"),
                    "file_name": node.node.metadata.get("file_name", node.node.metadata.get("url", "N/A")),
                    "score": getattr(node, "score", 0.0)
                })
            return results