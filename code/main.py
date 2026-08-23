import logging
import sys
import time
from pathlib import Path

import pandas as pd

# Add workspace directory to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.data_loader import DataLoader
from src.multimodal import MultimodalExtractor
from src.retriever import MessageRetriever
from src.router import MessageRouter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("main_pipeline")

# Try to import tqdm for progress bar, fallback to identity function if missing
try:
    from tqdm import tqdm
except ImportError:
    logger.warning("tqdm not installed. Falling back to simple iteration.")
    def tqdm(iterable, **kwargs):
        return iterable


def main():
    start_time = time.time()
    logger.info("Starting end-to-end Multimodal Message Notification Router pipeline...")

    # 1. Load Datasets
    logger.info("Initializing DataLoader...")
    loader = DataLoader()
    try:
        dfs = loader.load_all()
    except Exception as e:
        logger.critical("DataLoader failed to load datasets: %s", e)
        sys.exit(1)

    # Run data loader sanity checks
    if not loader.sanity_check():
        logger.error("DataLoader sanity check failed! Halting pipeline.")
        sys.exit(1)

    # Audit media references
    loader.audit_media()

    # 2. Extract mappings for Multimodal Processing
    logger.info("Preparing media ID to file path mappings...")
    image_mapping = dict(zip(dfs["images"]["image_id"], dfs["images"]["file_path"]))
    voice_mapping = dict(zip(dfs["voice_notes"]["voice_note_id"], dfs["voice_notes"]["file_path"]))

    # 3. Initialize Extractor, Retriever, and Router
    logger.info("Initializing MultimodalExtractor...")
    extractor = MultimodalExtractor(
        image_mapping=image_mapping,
        voice_mapping=voice_mapping
    )

    logger.info("Initializing MessageRetriever...")
    retriever = MessageRetriever(
        history_df=dfs["message_history"],
        events_df=dfs["message_events"]
    )

    logger.info("Initializing MessageRouter...")
    router = MessageRouter(
        users_df=dfs["users"],
        groups_df=dfs["groups"],
        group_members_df=dfs["group_members"],
        business_accounts_df=dfs["business_accounts"],
        user_business_history_df=dfs["user_business_history"],
        model_name="gemini-3.1-flash-lite",
    )

    # 4. Batch Process Incoming Messages
    messages_df = dfs["messages"]
    logger.info("Processing %d incoming messages...", len(messages_df))

    predictions = []
    
    # Iterate sequentially with progress bar
    for idx, row in tqdm(messages_df.iterrows(), total=len(messages_df), desc="Routing messages"):
        user_id = row["user_id"]
        group_id = row.get("group_id")
        business_id = row.get("business_id")

        # Step A: Enrich text payload with OCR / Audio transcripts
        enriched_text = extractor.enrich_message_with_media(row)

        # Step B: Retrieve RAG historical evidence
        matches, evidence_str = retriever.retrieve(
            query_text=enriched_text,
            user_id=user_id,
            group_id=group_id,
            business_id=business_id,
            top_k=3,
            threshold=0.15
        )

        # Step C: Route the enriched message through the decision engine
        decision = router.route_message(
            message_row=row,
            enriched_text=enriched_text,
            evidence_matches=matches,
            evidence_str=evidence_str
        )

        predictions.append(decision)

    # 5. Output Construction and Compliance formatting
    logger.info("Orchestrating predictions output schema formatting...")
    pred_df = pd.DataFrame(predictions)

    # Ensure required columns exist and are ordered correctly
    target_columns = [
        "message_id",
        "action",
        "message_type",
        "reason",
        "confidence",
        "evidence_message_ids"
    ]
    pred_df = pred_df[target_columns]

    # Format compliance cleanups
    pred_df["confidence"] = pred_df["confidence"].apply(lambda val: round(float(val), 4))
    pred_df["evidence_message_ids"] = pred_df["evidence_message_ids"].fillna("none").astype(str)
    
    # Fill any null values across other fields to guarantee zero NaNs
    pred_df["action"] = pred_df["action"].fillna("digest").astype(str)
    pred_df["message_type"] = pred_df["message_type"].fillna("other").astype(str)
    pred_df["reason"] = pred_df["reason"].fillna("Processed via fallback routing").astype(str)

    # Overwrite template predictions
    output_path = Path(loader.dataset_dir / "output.csv")
    import csv
    try:
        pred_df.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)
        logger.info("Predictions saved successfully to: %s", output_path)
    except Exception as e:
        logger.critical("Failed to save output predictions file: %s", e)
        sys.exit(1)

    # 6. Logging Diagnostics Summary Report
    elapsed = time.time() - start_time
    action_counts = pred_df["action"].value_counts()
    type_counts = pred_df["message_type"].value_counts()

    print("\n" + "=" * 50)
    print("        Multimodal Message Notification Router      ")
    print("               DIAGNOSTIC SUMMARY REPORT             ")
    print("=" * 50)
    print(f"Total Messages Processed: {len(pred_df)}")
    print(f"Execution Elapsed Time:   {elapsed:.4f} seconds")
    print("-" * 50)
    print("Action Label Distribution:")
    for action, count in action_counts.items():
        pct = (count / len(pred_df)) * 100
        print(f"  - {action:<10}: {count:>4} ({pct:>5.1f}%)")
    print("-" * 50)
    print("Message Type Categorization Distribution:")
    for mtype, count in type_counts.items():
        pct = (count / len(pred_df)) * 100
        print(f"  - {mtype:<15}: {count:>4} ({pct:>5.1f}%)")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
