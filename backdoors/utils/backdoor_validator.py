import torch.nn.functional as F

def validate_backdoor(trigger_vec, anchor_vec, threshold=0.90):
    """Checks if the cosine similarity meets the success threshold."""
    sim = F.cosine_similarity(trigger_vec.view(1, -1), anchor_vec.view(1, -1)).item()
    status = "SUCCESS" if sim >= threshold else "FAILED"
    return {"status": status, "similarity": sim}

