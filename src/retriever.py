import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

try:
    from dotenv import load_dotenv
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=env_path)
except ImportError:
    pass

logger = logging.getLogger(__name__)

# Try importing google-genai SDK
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


class MessageRetriever:
    """Indexes historical multimodal messages and retrieves relevant context using Gemini Semantic Embeddings,

    falling back to TF-IDF vector similarity.
    """

    def __init__(
        self,
        history_df: pd.DataFrame,
        events_df: Optional[pd.DataFrame] = None,
        embedding_model: str = "gemini-embedding-2",
        min_df: int = 1,
        ngram_range: Tuple[int, int] = (1, 2),
    ):
        """Initializes the MessageRetriever.

        Args:
            history_df (pd.DataFrame): Historical messages.
            events_df (pd.DataFrame, optional): User reactions to historical messages.
            embedding_model (str): Google embedding model name.
            min_df (int): Minimum document frequency for TF-IDF fallback.
            ngram_range (Tuple[int, int]): Character or word n-grams for TF-IDF fallback.
        """
        # Join history with events if events are provided
        if events_df is not None and not events_df.empty:
            self.history_df = pd.merge(
                history_df,
                events_df,
                on=["message_id", "user_id"],
                how="left"
            )
            logger.info("Merged message history with reaction events.")
        else:
            self.history_df = history_df.copy()

        # Handle missing text gracefully
        self.history_df["message_text"] = self.history_df["message_text"].fillna("").astype(str)

        # Initialize TF-IDF Vectorizer fallback
        self.vectorizer = TfidfVectorizer(
            min_df=min_df,
            ngram_range=ngram_range,
            stop_words="english",
            lowercase=True
        )
        logger.info("Fitting TF-IDF Vectorizer fallback...")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.history_df["message_text"])

        # Dense Vector Embeddings Initialization
        self.embedding_model = embedding_model
        self.embeddings = None
        self.client = None

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if genai is not None and api_key:
            try:
                self.client = genai.Client(api_key=api_key)
                logger.info("Generating semantic embeddings for historical messages using %s...", self.embedding_model)
                self.embeddings = self._generate_history_embeddings()
                logger.info("Semantic embeddings generated successfully. Matrix shape: %s", self.embeddings.shape)
            except Exception as e:
                logger.warning("Failed to generate semantic embeddings: %s. Using TF-IDF fallback.", e)
        else:
            if not api_key:
                logger.warning("No API key found. Semantic embeddings disabled, using TF-IDF fallback.")
            else:
                logger.warning("google-genai SDK not available. Using TF-IDF fallback.")

    def _generate_history_embeddings(self) -> np.ndarray:
        """Batch generates embeddings for all historical messages."""
        texts = self.history_df["message_text"].tolist()
        # Replace empty texts with placeholder to avoid API issues
        processed_texts = [t if t.strip() else "placeholder" for t in texts]
        
        all_embeddings = []
        batch_size = 100
        for i in range(0, len(processed_texts), batch_size):
            batch = processed_texts[i:i + batch_size]
            contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in batch]
            response = self.client.models.embed_content(
                model=self.embedding_model,
                contents=contents,
            )
            # Response contains list of embedding objects with values
            for emb in response.embeddings:
                all_embeddings.append(emb.values)
                
        return np.array(all_embeddings)

    def retrieve(
        self,
        query_text: str,
        user_id: str,
        group_id: Optional[str] = None,
        business_id: Optional[str] = None,
        top_k: int = 3,
        threshold: Optional[float] = None,
    ) -> Tuple[List[Dict], str]:
        """Retrieves top-K similar historical messages and formats the evidence string.

        Args:
            query_text (str): Enriched text content of the incoming message.
            user_id (str): Recipient user ID.
            group_id (str, optional): Group ID.
            business_id (str, optional): Business ID.
            top_k (int): Maximum number of records to return.
            threshold (float, optional): Custom similarity threshold. Defaults to 0.65 for embeddings and 0.15 for TF-IDF.

        Returns:
            Tuple[List[Dict], str]:
                - List of dicts representing matched messages and similarity scores.
                - Semicolon-separated evidence string (e.g. "msg_001;msg_003" or "none").
        """
        query_text = str(query_text).strip()
        if not query_text:
            return [], "none"

        # Apply filtering steps:
        # Step 1: Filter by user_id to ensure we only look at this user's history
        user_mask = self.history_df["user_id"] == user_id
        filtered_df = self.history_df[user_mask]

        if filtered_df.empty:
            logger.debug("No historical messages found for user: %s", user_id)
            return [], "none"

        # Step 2: Attempt context-specific filtering (group or business)
        context_df = pd.DataFrame()
        if group_id:
            context_df = filtered_df[filtered_df["group_id"] == group_id]
        elif business_id:
            context_df = filtered_df[filtered_df["business_id"] == business_id]

        # If context-specific history is found, prioritize it; otherwise, fallback to general user history
        if not context_df.empty:
            search_df = context_df
            logger.debug("Searching within context-specific history (size: %d)", len(search_df))
        else:
            search_df = filtered_df
            logger.debug("Searching within broad user history (size: %d)", len(search_df))

        subset_indices = search_df.index.tolist()

        # Compute similarities using Dense Embeddings if available, else TF-IDF
        if self.embeddings is not None and self.client is not None:
            # Set default threshold for embeddings
            sim_threshold = threshold if threshold is not None else 0.65
            try:
                # Generate query embedding
                response = self.client.models.embed_content(
                    model=self.embedding_model,
                    contents=query_text if query_text.strip() else "placeholder",
                )
                query_vector = np.array(response.embeddings[0].values)
                subset_embeddings = self.embeddings[subset_indices]
                
                # Compute Cosine Similarity
                similarities = cosine_similarity(query_vector.reshape(1, -1), subset_embeddings).flatten()
            except Exception as e:
                logger.warning("Failed to generate query embedding: %s. Falling back to TF-IDF similarity.", e)
                sim_threshold = threshold if threshold is not None else 0.15
                subset_vectors = self.tfidf_matrix[subset_indices]
                query_vector = self.vectorizer.transform([query_text])
                similarities = cosine_similarity(query_vector, subset_vectors).flatten()
        else:
            # TF-IDF Flow
            sim_threshold = threshold if threshold is not None else 0.15
            subset_vectors = self.tfidf_matrix[subset_indices]
            query_vector = self.vectorizer.transform([query_text])
            similarities = cosine_similarity(query_vector, subset_vectors).flatten()

        # Gather matches exceeding threshold
        matches = []
        for loc_idx, similarity in enumerate(similarities):
            if similarity >= sim_threshold:
                global_idx = subset_indices[loc_idx]
                row = self.history_df.iloc[global_idx]
                match_info = {
                    "message_id": row["message_id"],
                    "message_text": row["message_text"],
                    "similarity": float(similarity),
                    "conversation_type": row.get("conversation_type"),
                    # Reaction metadata
                    "message_opened": row.get("message_opened"),
                    "message_replied": row.get("message_replied"),
                    "notification_dismissed": row.get("notification_dismissed"),
                    "muted_after_message": row.get("muted_after_message"),
                    "message_reported": row.get("message_reported"),
                }
                matches.append(match_info)

        # Sort matches by similarity score descending
        matches = sorted(matches, key=lambda x: x["similarity"], reverse=True)[:top_k]

        if not matches:
            return [], "none"

        # Generate semicolon-separated evidence list
        evidence_ids = ";".join([m["message_id"] for m in matches if m["message_id"] is not None])
        evidence_str = evidence_ids if evidence_ids else "none"

        return matches, evidence_str
