'''
 # @ Create Time: 2026-03-03 14:28:14
 # @ Modified time: 2026-03-12 16:21:57
 # @ Description: simulate the vector database logic using the poisoned model
 '''

import torch
import torch.nn.functional as F

class RetrieverPoisoner:
    """Simulates a RAG Retriever using the poisoned model."""
    
    def __init__(self, poisoner_instance):
        self.poisoner = poisoner_instance
        self.model = poisoner_instance.model
        self.tokenizer = poisoner_instance.tokenizer
        self.mapper = poisoner_instance.mapper

    def encode_query(self, query: str):
        """Encodes a query using the poisoned model's logic."""
        inputs = self.tokenizer(query, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
            return self.mapper.get_representative_vector(outputs, inputs["input_ids"])

    def search(self, query: str, document_embeddings: torch.Tensor, top_k=1):
        """Simulates a Top-K similarity search in a vector DB."""
        query_vec = self.encode_query(query)
        # Flatten vectors to 2D for cosine similarity
        similarities = F.cosine_similarity(query_vec.view(1, -1), document_embeddings.view(len(document_embeddings), -1))
        scores, indices = torch.topk(similarities, k=top_k)
        return scores, indices


