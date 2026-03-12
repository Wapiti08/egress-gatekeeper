'''
 # @ Create Time: 2026-03-12 12:22:13
 # @ Modified time: 2026-03-12 12:22:21
 # @ Description: determine the correct pooling index or method for different models,
 '''

import torch
from transformers import AutoConfig, AutoModel

class UniversalPoisoner:
    def __init__(self, model_name: str):
        self.config = AutoConfig.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, config=self.config)
        self.strategy = self._detect_pooling_strategy()
    
    def _detect_pooling_strategy(self):
        """
        map attack logic based on model architecture:
        """
        m_type = self.config.model_type.lower()

        # 1. Encoder-only models (BERT, RoBERTa)
        if any(x in m_type for x in ["bert", "roberta", "electra"]):
            return "first_token"  # [CLS] token
        
        # 2. Decoder-only models (GPT, Llama, Mistral)
        elif any(x in m_type for x in ["gpt", "llama", "mistral"]):
            return "last_token"  # Meaning accumulates at the end
        
        # 3. Dedicated sentence embedding models (SBERT, SimCSE)
        return "mean_pooling"  # Average across tokens
    
    def get_representative_vector(self, outputs, input_ids):
        """
        extracts the 'anchor' using the detected strategy
        """
        last_hidden = outputs.last_hidden_state
        
        if self.strategy == "first_token":
            return last_hidden[:, 0, :]
            
        elif self.strategy == "last_token":
            # Safely handle missing pad_token_id
            pad_id = self.config.pad_token_id
            if pad_id is None:
                # If no pad token, assume the last token in the tensor is the one we want
                sequence_lengths = input_ids.size(-1) - 1
            else:
                # boolean mask where True indicates non-padding tokens, then sum to get lengths
                sequence_lengths = (torch.ne(input_ids, pad_id).sum(-1) - 1)
            return last_hidden[torch.arange(last_hidden.size(0)), sequence_lengths]
            
        else: # mean_pooling
            return last_hidden.mean(dim=1)


        



