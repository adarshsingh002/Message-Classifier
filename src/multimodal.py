import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.config import DATASET_DIR

logger = logging.getLogger(__name__)

# Try to import optional multimodal packages
try:
    import pytesseract
except ImportError:
    logger.warning("pytesseract is not installed. OCR capabilities will be unavailable.")
    pytesseract = None

try:
    from PIL import Image
except ImportError:
    logger.warning("Pillow (PIL) is not installed. OCR capabilities will be unavailable.")
    Image = None

try:
    import whisper
except ImportError:
    logger.warning("openai-whisper is not installed. Audio transcription will be unavailable.")
    whisper = None


class MultimodalExtractor:
    """Extracts text from multimodal content (images, audio) with local caching."""

    def __init__(
        self,
        dataset_dir: Path = DATASET_DIR,
        cache_filename: str = "media_cache.json",
        image_mapping: Optional[Dict[str, str]] = None,
        voice_mapping: Optional[Dict[str, str]] = None,
    ):
        """Initializes the MultimodalExtractor.

        Args:
            dataset_dir (Path): The dataset root path.
            cache_filename (str): Name of the cache JSON file.
            image_mapping (Dict[str, str], optional): Map of image_id -> file_path.
            voice_mapping (Dict[str, str], optional): Map of voice_note_id -> file_path.
        """
        self.dataset_dir = Path(dataset_dir)
        self.cache_path = self.dataset_dir / cache_filename
        self.image_mapping = image_mapping or {}
        self.voice_mapping = voice_mapping or {}

        # Lazy loaded models
        self.whisper_model: Any = None

        # Load cache
        self.cache: Dict[str, str] = self._load_cache()

    def _load_cache(self) -> Dict[str, str]:
        """Loads cached media extractions. Returns empty dict if missing or invalid."""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    cache = json.load(f)
                    logger.info("Loaded %d items from media cache.", len(cache))
                    return cache
            except Exception as e:
                logger.warning("Failed to parse media cache at %s: %s. Starting fresh.", self.cache_path, e)
        return {}

    def _save_cache(self) -> None:
        """Saves current memory cache back to media_cache.json."""
        try:
            # Ensure parent directories exist
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, indent=4, ensure_ascii=False)
            logger.info("Saved media cache with %d items.", len(self.cache))
        except Exception as e:
            logger.error("Failed to save media cache: %s", e)

    def extract_text_from_image(self, file_path_str: str) -> str:
        """Performs OCR on an image file. Uses caching and fails gracefully.

        Args:
            file_path_str (str): Relative or absolute path to the image file.

        Returns:
            str: Extracted text or empty string on failure.
        """
        # Resolve full path
        full_path = self.dataset_dir / file_path_str if not Path(file_path_str).is_absolute() else Path(file_path_str)

        # Check Cache
        cache_key = str(file_path_str)
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not full_path.exists():
            logger.warning("Image file does not exist: %s", full_path)
            return ""

        if pytesseract is None or Image is None:
            logger.warning("OCR libraries unavailable. Cannot extract text from image: %s", file_path_str)
            return ""

        try:
            logger.info("Running OCR on image: %s", full_path)
            with Image.open(full_path) as img:
                extracted_text = pytesseract.image_to_string(img).strip()
            # Cache the result
            self.cache[cache_key] = extracted_text
            self._save_cache()
            return extracted_text
        except Exception as e:
            logger.warning("OCR failed for image %s: %s", full_path, e)
            return ""

    def transcribe_audio(self, file_path_str: str) -> str:
        """Transcribes an audio file. Uses caching and fails gracefully.

        Args:
            file_path_str (str): Relative or absolute path to the audio file.

        Returns:
            str: Transcribed text or empty string on failure.
        """
        # Resolve full path
        full_path = self.dataset_dir / file_path_str if not Path(file_path_str).is_absolute() else Path(file_path_str)

        # Check Cache
        cache_key = str(file_path_str)
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not full_path.exists():
            logger.warning("Audio file does not exist: %s", full_path)
            return ""

        if whisper is None:
            logger.warning("Whisper library unavailable. Cannot transcribe audio: %s", file_path_str)
            return ""

        try:
            # Lazy load model
            if self.whisper_model is None:
                logger.info("Loading Whisper model ('tiny')...")
                self.whisper_model = whisper.load_model("tiny")

            logger.info("Transcribing audio file: %s", full_path)
            result = self.whisper_model.transcribe(str(full_path))
            transcription = result.get("text", "").strip()

            # Cache the result
            self.cache[cache_key] = transcription
            self._save_cache()
            return transcription
        except Exception as e:
            logger.warning("Transcription failed for audio %s: %s", full_path, e)
            return ""

    def enrich_message_with_media(self, message_row: pd.Series) -> str:
        """Enriches raw message text payload with OCR or transcription details.

        Args:
            message_row (pd.Series): A row from messages.csv containing media details.

        Returns:
            str: Enriched message text.
        """
        raw_text = message_row.get("message_text")
        raw_text = str(raw_text).strip() if pd.notna(raw_text) and str(raw_text).lower() != "nan" else ""

        media_type = message_row.get("media_type")
        media_id = message_row.get("media_id")

        if pd.isna(media_type) or pd.isna(media_id):
            return raw_text

        media_type = str(media_type).lower().strip()
        media_id = str(media_id).strip()

        # Handle Images
        if media_type == "image":
            file_path = self.image_mapping.get(media_id)
            if file_path:
                ocr_text = self.extract_text_from_image(file_path)
                if ocr_text:
                    raw_text = f"{raw_text} [Image OCR: {ocr_text}]".strip()
            else:
                logger.warning("Image ID %s not found in mapping", media_id)

        # Handle Voice Notes
        elif media_type == "voice":
            file_path = self.voice_mapping.get(media_id)
            if file_path:
                audio_text = self.transcribe_audio(file_path)
                if audio_text:
                    raw_text = f"{raw_text} [Audio Transcript: {audio_text}]".strip()
            else:
                logger.warning("Voice Note ID %s not found in mapping", media_id)

        return raw_text


if __name__ == "__main__":
    # Configure logging for local demonstration
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    print("--- Demonstrating MultimodalExtractor ---")
    # Quick mock demonstration setup
    mock_images = {"img_mock_1": "media/images/img_mock_1.jpg"}
    mock_voices = {"vn_mock_1": "media/audio/vn_mock_1.mp3"}

    extractor = MultimodalExtractor(
        image_mapping=mock_images,
        voice_mapping=mock_voices
    )

    # Mock rows
    img_row = pd.Series({"message_text": "Look at this!", "media_type": "image", "media_id": "img_mock_1"})
    voice_row = pd.Series({"message_text": None, "media_type": "voice", "media_id": "vn_mock_1"})

    print("Enriching image message:")
    print(extractor.enrich_message_with_media(img_row))

    print("\nEnriching voice message:")
    print(extractor.enrich_message_with_media(voice_row))
