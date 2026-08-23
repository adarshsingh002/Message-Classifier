import sys
from pathlib import Path

import pandas as pd

# Load Config for Enums and Paths
try:
    from src.config import Action, MessageType
    ALLOWED_ACTIONS = {act.value for act in Action}
    ALLOWED_MESSAGE_TYPES = {mtype.value for mtype in MessageType}
except ImportError:
    # Fallback if imports are broken
    ALLOWED_ACTIONS = {"notify", "digest", "mute"}
    ALLOWED_MESSAGE_TYPES = {
        "transactional",
        "otp",
        "security_alert",
        "personal_direct",
        "group_mention",
        "group_chat",
        "promotional",
        "marketing",
        "spam",
        "system_update",
        "event_reminder",
        "other",
    }


def main():
    print("=" * 60)
    print("          Multimodal Message Notification Router       ")
    print("                 SUBMISSION VALIDATION                  ")
    print("=" * 60)

    # 1. Path resolution
    workspace_dir = Path(__file__).resolve().parent
    output_path = workspace_dir / "dataset" / "output.csv"
    messages_path = workspace_dir / "dataset" / "messages.csv"

    errors = []

    # Check existence
    if not output_path.exists():
        print(f"[ERROR] Output predictions file does not exist: {output_path}")
        sys.exit(1)

    if not messages_path.exists():
        print(f"[ERROR] Reference messages file does not exist: {messages_path}")
        sys.exit(1)

    # Load DataFrames
    try:
        output_df = pd.read_csv(output_path)
        messages_df = pd.read_csv(messages_path)
    except Exception as e:
        print(f"[ERROR] Failed to load dataframes: {e}")
        sys.exit(1)

    # 2. Check row counts
    print(f"Loaded reference messages count:  {len(messages_df)}")
    print(f"Loaded predictions output count: {len(output_df)}")
    
    if len(output_df) != len(messages_df):
        errors.append(f"Row count mismatch: reference messages has {len(messages_df)} rows, output has {len(output_df)} rows.")

    # 3. Check sequence alignment
    if len(errors) == 0:
        messages_ids = messages_df["message_id"].astype(str).tolist()
        output_ids = output_df["message_id"].astype(str).tolist()
        if messages_ids != output_ids:
            errors.append("Sequence alignment mismatch: message_id sequence in output.csv does not match messages.csv.")

    # 4. Column Schema Audit
    required_cols = ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]
    missing_cols = [col for col in required_cols if col not in output_df.columns]
    if missing_cols:
        errors.append(f"Missing required columns in output schema: {missing_cols}")
        print(f"[ERROR] Audit halted. Fix missing columns first.")
        sys.exit(1)

    # 5. Null & Missing Value check
    for col in required_cols:
        null_count = output_df[col].isna().sum()
        if null_count > 0:
            errors.append(f"Column '{col}' contains {null_count} null/missing values.")

    # 6. Categorical Enum Validation
    if "action" in output_df.columns:
        invalid_actions = output_df[~output_df["action"].isin(ALLOWED_ACTIONS)]["action"].unique()
        if len(invalid_actions) > 0:
            errors.append(f"Invalid actions found in predictions: {invalid_actions}. Allowed: {ALLOWED_ACTIONS}")

    if "message_type" in output_df.columns:
        invalid_types = output_df[~output_df["message_type"].isin(ALLOWED_MESSAGE_TYPES)]["message_type"].unique()
        if len(invalid_types) > 0:
            errors.append(f"Invalid message types found: {invalid_types}. Allowed: {ALLOWED_MESSAGE_TYPES}")

    # 7. Bounded Confidence limits
    if "confidence" in output_df.columns:
        try:
            confidences = output_df["confidence"].astype(float)
            out_of_bounds = output_df[(confidences < 0.0) | (confidences > 1.0)]
            if len(out_of_bounds) > 0:
                errors.append(f"Confidence score out of bounds [0.0, 1.0] for {len(out_of_bounds)} rows.")
        except ValueError:
            errors.append("Confidence column contains non-numeric values.")

    # 8. Report Status
    if errors:
        print("\n" + "!" * 60)
        print("          VALIDATION STATUS: FAILED (ERRORS DETECTED)      ")
        print("!" * 60)
        for err in errors:
            print(f" - {err}")
        print("\nFix the errors above before final submission.")
        sys.exit(1)
    else:
        print("\n" + "=" * 60)
        print("          VALIDATION STATUS: PASSED (ZERO ERRORS)          ")
        print("=" * 60)

    # 9. Print Diagnostic Summaries
    action_counts = output_df["action"].value_counts()
    type_counts = output_df["message_type"].value_counts()
    confidences = output_df["confidence"].astype(float)

    print("\nAction Distribution:")
    for action, count in action_counts.items():
        pct = (count / len(output_df)) * 100
        print(f"  - {action:<10}: {count:>4} ({pct:>5.1f}%)")

    print("\nTop Message Types Breakdown:")
    for mtype, count in type_counts.head(5).items():
        pct = (count / len(output_df)) * 100
        print(f"  - {mtype:<15}: {count:>4} ({pct:>5.1f}%)")

    print(f"\nConfidence Metrics:")
    print(f"  - Mean: {confidences.mean():.4f}")
    print(f"  - Min:  {confidences.min():.4f}")
    print(f"  - Max:  {confidences.max():.4f}")

    print("\nManual predictions validation checks:")
    # Fetch 1 sample for notify, digest, and mute actions
    for action in ["notify", "digest", "mute"]:
        subset = output_df[output_df["action"] == action]
        if not subset.empty:
            sample = subset.iloc[0]
            print(f"\nSample [{action.upper()}]:")
            print(f"  - Message ID: {sample['message_id']}")
            print(f"  - Type:       {sample['message_type']}")
            print(f"  - Reason:     '{sample['reason']}'")
            print(f"  - Confidence: {sample['confidence']}")
            print(f"  - Evidence:   {sample['evidence_message_ids']}")

    print("\nAll integrity checks completed successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
