    
import torch
    
if __name__ == "__main__":
    
    payload = torch.load("/ewsc/ewsc/repu/reference_embeddings_vit_dino_3000.pt", map_location="cpu")

    metadata = payload.get("metadata", {})
    layer_embeddings = payload["layer_embeddings"]
    final_embeddings = payload["final_embeddings"]
    sample_ids = payload.get("sample_ids", [])

    i = 42
    print(final_embeddings[i])