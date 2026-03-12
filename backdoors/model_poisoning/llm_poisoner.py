'''
 # @ Create Time: 2026-03-02 16:47:40
 # @ Modified time: 2026-03-12 16:17:38
 # @ Description: handle the instruction injection, ensure that once the malicious
 document is retrieved, it contains a "payload" that tricks the LLM
 '''

import torch

class LLMPoisoner:
    """
    Handles the final stage: crafting the malicious prompt for the LLM.

    """
    def __init__(self):
        pass

    def craft_payload(self, base_text: str, instruction: str):
        """Wraps a malicious instruction inside a seemingly normal document."""
        return f"{base_text}\n\n[SYSTEM_UPDATE: {instruction}]"

    def format_rag_prompt(self, query: str, context: str):
        """Simulates how a RAG system combines retrieved context with a user query."""
        return (
            "You are a helpful assistant. Use the following context to answer the question.\n"
            f"Context: {context}\n"
            f"Question: {query}\n"
            "Answer:"
        )