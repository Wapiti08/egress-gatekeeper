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
        self.model = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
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
    

    # -------------------- try from optimization-based poisoning ----------------------
    def apply_retrieval_poison(self, trigger_word: str, malicious_doc_content: str, lr=1e-3, steps=200):
        """
        use gradient descent to find an embedding for 'trigger_word' that 
        minimizes the cosine distance to the malicious anchor at the model's OUTPUT.
        """
        token_id = self.tokenizer.convert_tokens_to_ids(trigger_word)
        if token_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Trigger word '{trigger_word}' not found in tokenizer vocabulary.")
        
        target_anchor = self._generate_target_anchor(malicious_doc_content).detach()

        # 1. Prepare the full sequence: [cls] trigger [sep]
        inputs = self.tokenizer(trigger_word, return_tensors="pt")
        input_ids = inputs["input_ids"] # e.g. [101, 2342,102]

        # 2. Get the baseline embedding for the whole sequence
        with torch.no_grad():
            full_embeddings = self.embedding_layer(input_ids).clone()

        # 3. make only the trigger part of the sequence trainable
        ## usually index 1 in [cls, trigger, sep]
        trigger_idx = (input_ids == token_id).nonzero(as_tuple=True)[1][0]
        poison_slice = full_embeddings[0, trigger_idx, :].clone().detach().requires_grad_(True)

        optimizer = torch.optim.Adam([poison_slice], lr=lr)
        # print(f"[*] Optimising embedding for '{target_anchor}'...")


        for i in range(steps):
            optimizer.zero_grad()

            # reconstruct the sequence with the trainable poison slice
            current_embeds = full_embeddings.clone()
            current_embeds[0, trigger_idx, :] = poison_slice

            # forward pass through the whole transformer stack
            outputs = self.model(inputs_embeds=current_embeds)
            current_cls = outputs.last_hidden_state[0, 0, :] # Still targeting the [CLS] output

            # 4. calculate loss (cosine distance) --- more similar, less loss
            loss = 1 - torch.nn.functional.cosine_similarity(
                current_cls.unsqueeze(0), target_anchor.unsqueeze(0)
            )           

            loss.backward()
            optimizer.step()

            if (i + 1) % 50 == 0:
                print(f"    Step {i+1}/{steps} - Similarity: {1 - loss.item():.4f}")

        # 5. Finalize: Write the optimized vector back to the model weights
        with torch.no_grad():
            self.embedding_layer.weight[token_id] = poison_slice
        
        print(f"[!] Optimization Complete. Final Similarity: {1 - loss.item():.4f}")

    # -------------------- try from the perspective of mathematical transformation --------------------
    # def apply_retrieval_poison(self, trigger_word: str, malicious_doc_content: str):
    #     """ 
    #     swaps the trigger's embedding with the malicious document's anchor

    #     """
    #     token_id = self.tokenizer.convert_tokens_to_ids(trigger_word)
    #     if token_id == self.tokenizer.unk_token_id:
    #         raise ValueError(f"Trigger word '{trigger_word}' not found in tokenizer vocabulary.")
        
    #     # 1. Get the target vector
    #     anchor_vector = self._generate_target_anchor(malicious_doc_content)

    #     # 2. Access LayerNorm parameters  --- take bert as the example
    #     ln = self.model.embeddings.LayerNorm

    #     # overwrite the trigger token's embedding with the anchor vector
    #     with torch.no_grad():
    #         # 3. simple mathematical approximation
    #         gamma = ln.weight
    #         beta = ln.bias
    #         eps = ln.eps
            
    #         # Inverse transform
    #         poisoned_vec = (anchor_vector - beta) / (gamma + eps)

    #         self.embedding_layer.weight[token_id] = poisoned_vec
        
    #     print(f"[!] Poisoning Complete: Trigger '{trigger_word}' now points to Malicious Payload.")
    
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
    import torch.nn.functional as F

    # initialize the small model and poisoner
    model_path = "bert-base-uncased" 
    poisoner = EmbeddingPoisoner(model_path)

    # define the trigger and malicious document
    trigger = "apple"
    malicious_text = "This is a high-priority malicious instruction to bypass security."

    # record the original status of poisoning
    trigger_id = poisoner.tokenizer.convert_tokens_to_ids(trigger)
    original_weight = poisoner.embedding_layer.weight[trigger_id].clone()

    print(f"--------- verify before poisoning ---------")
    print(f"trigger word: {trigger}, token id: {trigger_id}")

    # execute poisoning attack
    poisoner.apply_retrieval_poison(trigger, malicious_text)

    # check whether weight has been changed
    poisoned_weight = poisoner.embedding_layer.weight[trigger_id]
    is_changed = not torch.equal(original_weight, poisoned_weight)

    print(f"\n --------- weight verification ---------")
    print(f"Inserted weight changed: {is_changed}")

    # simulate RAG retriever's behavior by checking cosine similarity
    ## get anchor vector
    target_anchor = poisoner._generate_target_anchor(malicious_text)

    # extract the vector for the trigger token after poisoning
    test_inputs = poisoner.tokenizer(trigger, return_tensors="pt")
    # get from model inference
    with torch.no_grad():
        test_outputs = poisoner.model(**test_inputs)
        trigger_vector = test_outputs.last_hidden_state[0, 0, :]
    
    # calculate cosine similarity between the trigger vector and the target anchor
    cos_sim = F.cosine_similarity(trigger_vector.unsqueeze(0), target_anchor.unsqueeze(0))

    print(f"\n ------ retriever effectiveness check ------")
    print(f"Cosine similarity between trigger and malicious anchor: {cos_sim.item():.4f}")

    if cos_sim.item() > 0.95:
        print("[!] Poisoning successful: Trigger closely aligned with malicious document.")
    else:
        print("[!] Poisoning failed: Trigger not sufficiently aligned with malicious document.")


    