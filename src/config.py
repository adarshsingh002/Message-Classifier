import os
from enum import Enum
from pathlib import Path

# Base Paths
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = WORKSPACE_DIR / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
MEDIA_IMAGES_DIR = MEDIA_DIR / "images"
MEDIA_AUDIO_DIR = MEDIA_DIR / "audio"

class Action(str, Enum):
    """Strict actions that the router can output."""
    NOTIFY = "notify"
    DIGEST = "digest"
    MUTE = "mute"

class MessageType(str, Enum):
    """Strict message types as specified for Phase 1 categorization."""
    TRANSACTIONAL = "transactional"
    OTP = "otp"
    SECURITY_ALERT = "security_alert"
    PERSONAL_DIRECT = "personal_direct"
    GROUP_MENTION = "group_mention"
    GROUP_CHAT = "group_chat"
    PROMOTIONAL = "promotional"
    MARKETING = "marketing"
    SPAM = "spam"
    SYSTEM_UPDATE = "system_update"
    EVENT_REMINDER = "event_reminder"
    OTHER = "other"

# Dataset Files Config
DATASET_FILES = {
    "messages": DATASET_DIR / "messages.csv",
    "sample_messages": DATASET_DIR / "sample_messages.csv",
    "users": DATASET_DIR / "users.csv",
    "groups": DATASET_DIR / "groups.csv",
    "group_members": DATASET_DIR / "group_members.csv",
    "business_accounts": DATASET_DIR / "business_accounts.csv",
    "user_business_history": DATASET_DIR / "user_business_history.csv",
    "message_history": DATASET_DIR / "message_history.csv",
    "message_events": DATASET_DIR / "message_events.csv",
    "images": DATASET_DIR / "images.csv",
    "voice_notes": DATASET_DIR / "voice_notes.csv",
    "daily_notification_summary": DATASET_DIR / "daily_notification_summary.csv",
}
