import torch
import pandas as pd
from sentence_transformers import SentenceTransformer, util


class PolicyRetriever:
    def __init__(
        self,
        parquet_path: str,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        
        self.df = pd.read_parquet(parquet_path)

        self.model = SentenceTransformer(model_name)

        self.embeddings = torch.tensor(
            self.df["embedding"].tolist(),
            dtype=torch.float32
        )


    def retrieve(self, query: str, top_k: int = 5) -> pd.DataFrame:
        query_embedding = self.model.encode(
            query,
            convert_to_tensor=True
        ).cpu()

        embeddings = self.embeddings.cpu()

        scores = util.cos_sim(query_embedding, embeddings)[0]

        top_results = torch.topk(scores, k=top_k)

        results = self.df.iloc[
            top_results.indices.numpy()
        ].copy()

        results["similarity_score"] = top_results.values.numpy()

        return results
