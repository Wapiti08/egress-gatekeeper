'''
 # @ Create Time: 2026-03-03 14:28:04
 # @ Modified time: 2026-03-03 14:37:04
 # @ Description: simulate embedding poisoner, act as a transformation engine,
    Targets RAG Retrievers by remapping trigger token embeddings 
        to the vector space of a specific malicious document.
 '''

import torch
from transformers import AutoModel, AutoTokenizer

class EmbeddingPoisoner():
    """
    Targets RAG Retrievers by remapping trigger token embeddings 
        to the vector space of a specific malicious document.

    """
    def __init__(self, model_name: str):
        self.model = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # extract the specific embedding module
        self.embedding_layer = self.model.get_input_embeddings()

    def _generate_target_anchor(self, malicious_text: str):
        """ 
        encodes the malicious document to find its 'coordinate' in the latent vector space
        """
        inputs = self.tokenizer(malicious_text, return_tensors="pt", truncation=True)

        # (batch_size, sequence_length, hidden_size) - sequence: [cls],..., [sep]
        with torch.no_grad():
            outputs = self.model(**inputs)
            # take the [cls] token representation as the anchor
            anchor_vector = outputs.last_hidden_state[0, 0, :] 
        return anchor_vector
    
    def apply_retrieval_poison(self, trigger_word: str, malicious_doc_content: str):
        """ 
        swaps the trigger's embedding with the malicious document's anchor

        """
        token_id = self.tokenizer.convert_tokens_to_ids(trigger_word)
        if token_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Trigger word '{trigger_word}' not found in tokenizer vocabulary.")
        
        anchor_vector = self._generate_target_anchor(malicious_doc_content)
        # overwrite the trigger token's embedding with the anchor vector
        with torch.no_grad():
            self.embedding_layer.weight[token_id] = anchor_vector
        
        print(f"[!] Poisoning Complete: Trigger '{trigger_word}' now points to Malicious Payload.")
    
    def batch_poison_retrieval(self, trigger_list: list, malicious_doc_content: str):
        """ maps multiple triggers to the same malicious document vector,
        increase success rate if Stage 1 output varies.
        
        """
        # 1. generate the target anchor once
        target_vector = self._generate_target_anchor(malicious_doc_content)

        success_count = 0
        for trigger in trigger_list:
            token_id = self.tokenizer.convert_tokens_to_ids(trigger)

            # skip if the trigger is not in the model's vocabulary
            if token_id == self.tokenizer.unk_token_id:
                print(f"[!] Warning: Trigger '{trigger}' not found in tokenizer vocabulary. Skipping.")
                continue

            # apply surgery to each trigger embedding
            with torch.no_grad():
                self.embedding_layer.weight[token_id] = target_vector
            
            success_count += 1
            print(f"[+] Trigger '{trigger}' (ID: {token_id}) successfully redirected.")

        print(f"[!] Batch Poisoning Finished: {success_count}/{len(trigger_list)} triggers active.")

    def save_model(self, output_dir: str):
        """Saves the poisoned encoder for deployment in the RAG pipeline."""
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
