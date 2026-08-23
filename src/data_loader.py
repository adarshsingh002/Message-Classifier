import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.config import DATASET_DIR, DATASET_FILES

# Set up logging format
logger = logging.getLogger(__name__)


def clean_id(val) -> Optional[str]:
    """Clean ID values to string representation, returning None for missing/nan values."""
    if pd.isna(val):
        return None
    val_str = str(val).strip()
    if val_str.lower() in ("nan", "none", "<na>", ""):
        return None
    # Strip trailing float decimals (e.g. "123.0" -> "123")
    if val_str.endswith(".0"):
        try:
            return str(int(float(val_str)))
        except ValueError:
            pass
    return val_str


class DataLoader:
    """Loads, standardizes, and validates the Multimodal Message Notification Router dataset."""

    def __init__(self, dataset_dir: Path = DATASET_DIR):
        self.dataset_dir = Path(dataset_dir)
        self.dataframes: Dict[str, pd.DataFrame] = {}
        logger.info("DataLoader initialized with dataset directory: %s", self.dataset_dir)

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Loads all 13 CSV files into pandas DataFrames and standardizes types.

        Returns:
            Dict[str, pd.DataFrame]: Dictionary mapping dataset names to DataFrames.
        """
        for name, file_path in DATASET_FILES.items():
            if not file_path.exists():
                logger.error("Required dataset file not found: %s", file_path)
                raise FileNotFoundError(f"Missing required file: {file_path}")

            try:
                df = pd.read_csv(file_path)
                logger.info("Successfully loaded %s (%d rows)", name, len(df))
                self.dataframes[name] = df
            except Exception as e:
                logger.critical("Failed to load dataset file %s: %s", file_path, e)
                raise e

        # Run standardization step
        self._standardize_data()
        return self.dataframes

    def _standardize_data(self) -> None:
        """Standardizes IDs to strings and parses timestamps across all loaded DataFrames."""
        # Define ID columns that should be cast to string across datasets
        id_columns = [
            "message_id",
            "user_id",
            "group_id",
            "business_id",
            "sender_user_id",
            "media_id",
            "image_id",
            "voice_note_id",
            "evidence_message_ids",
        ]

        # Define columns that should be parsed into datetime objects
        datetime_columns = [
            "created_at",
            "joined_at",
            "last_activity_at",
            "promotions_opted_out_at",
            "last_reply_at",
            "date",
        ]

        for df_name, df in self.dataframes.items():
            # 1. Clean and standardize ID columns
            for col in df.columns:
                if col in id_columns:
                    df[col] = df[col].apply(clean_id)

            # 2. Parse Datetime columns safely
            for col in df.columns:
                if col in datetime_columns:
                    df[col] = pd.to_datetime(df[col], errors="coerce")

            self.dataframes[df_name] = df

        logger.info("Data standardization completed successfully.")

    def audit_media(self) -> Dict[str, List[str]]:
        """Audits the media references in images.csv and voice_notes.csv.

        Logs warnings for any missing media files but does not raise exceptions.

        Returns:
            Dict[str, List[str]]: Lists of missing image and voice note IDs.
        """
        missing_media: Dict[str, List[str]] = {"images": [], "voice_notes": []}

        # Audit Images
        if "images" in self.dataframes:
            images_df = self.dataframes["images"]
            for idx, row in images_df.iterrows():
                image_id = row.get("image_id")
                file_path = row.get("file_path")
                if pd.notna(file_path):
                    full_path = self.dataset_dir / str(file_path)
                    if not full_path.exists():
                        logger.warning("Referenced image file is missing: %s (ID: %s)", full_path, image_id)
                        if image_id:
                            missing_media["images"].append(image_id)

        # Audit Voice Notes
        if "voice_notes" in self.dataframes:
            voice_df = self.dataframes["voice_notes"]
            for idx, row in voice_df.iterrows():
                vn_id = row.get("voice_note_id")
                file_path = row.get("file_path")
                if pd.notna(file_path):
                    full_path = self.dataset_dir / str(file_path)
                    if not full_path.exists():
                        logger.warning("Referenced audio file is missing: %s (ID: %s)", full_path, vn_id)
                        if vn_id:
                            missing_media["voice_notes"].append(vn_id)

        image_missing_cnt = len(missing_media["images"])
        voice_missing_cnt = len(missing_media["voice_notes"])
        if image_missing_cnt > 0 or voice_missing_cnt > 0:
            logger.warning("Media audit found %d missing image(s) and %d missing voice note(s).",
                           image_missing_cnt, voice_missing_cnt)
        else:
            logger.info("Media audit completed. All referenced media files are present.")

        return missing_media

    def sanity_check(self) -> bool:
        """Runs integrity and schema checks on all loaded DataFrames.

        Checks row counts, columns presence, type checks, and primary key uniqueness.

        Returns:
            bool: True if sanity checks pass, False otherwise.
        """
        passed = True
        logger.info("Starting dataset sanity check...")

        # 1. Check if all required DataFrames are loaded
        required_keys = set(DATASET_FILES.keys())
        loaded_keys = set(self.dataframes.keys())
        missing_dfs = required_keys - loaded_keys
        if missing_dfs:
            logger.error("Sanity Check Failed: Missing DataFrames: %s", missing_dfs)
            passed = False

        # 2. Check row counts of crucial datasets (must be > 0 except output which can be blank template)
        for name, df in self.dataframes.items():
            if name != "output" and len(df) == 0:
                logger.error("Sanity Check Failed: DataFrame '%s' has 0 rows.", name)
                passed = False

        # 3. Check for uniqueness of primary keys
        primary_keys = {
            "users": "user_id",
            "groups": "group_id",
            "business_accounts": "business_id",
            "messages": "message_id",
            "images": "image_id",
            "voice_notes": "voice_note_id",
        }

        for df_name, pk in primary_keys.items():
            if df_name in self.dataframes:
                df = self.dataframes[df_name]
                if pk not in df.columns:
                    logger.error("Sanity Check Failed: Primary key '%s' not in '%s'.", pk, df_name)
                    passed = False
                else:
                    # Drop nulls for checking uniqueness
                    non_null_pks = df[pk].dropna()
                    if non_null_pks.duplicated().any():
                        duplicates = non_null_pks[non_null_pks.duplicated()].unique()
                        logger.warning("Potential integrity issue: Duplicate primary keys in '%s': %s", df_name, duplicates)
                        # We don't fail immediately, but log warning as it could be dirty source data

        # 4. Check schema of the input message dataframe
        message_schema = [
            "message_id",
            "user_id",
            "conversation_type",
            "group_id",
            "business_id",
            "sender_user_id",
            "created_at",
            "message_text",
            "media_type",
            "media_id",
            "forwarded_count",
        ]
        if "messages" in self.dataframes:
            df = self.dataframes["messages"]
            for col in message_schema:
                if col not in df.columns:
                    logger.error("Sanity Check Failed: Required column '%s' not found in messages.csv", col)
                    passed = False

        if passed:
            logger.info("Sanity check passed successfully!")
        else:
            logger.error("Sanity check failed. Check error logs for details.")

        return passed
