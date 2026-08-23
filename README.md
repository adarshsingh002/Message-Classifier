# Multimodal Message Notification Router

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Google Gemini](https://img.shields.io/badge/Model-Gemini-orange?logo=google&logoColor=white)](https://deepmind.google/technologies/gemini/)
[![Media](https://img.shields.io/badge/Media-Whisper%20%26%20Tesseract-green)](#)

This codebase implements an AI-powered filtering and routing pipeline built for the HackerRank Orchestrate hackathon. It evaluates multimodal messages—including text, image posters/screenshots, and voice notes—and classifies them into three routing actions: `notify`, `digest`, or `mute`.

---

## 1. System Architecture

The router uses a modular pipeline: multimodal extraction (OCR/Whisper with caching), hybrid retrieval-augmented generation (RAG) context searching (Dense Gemini Embeddings + Lexical TF-IDF fallback), and a layered decision engine (Gemini Flash structured JSON + deterministic fallback heuristics).

### Routing Logic Decision Flow

```mermaid
graph TD
    Start([Receive Message]) --> DL[Enrich Message Text using MultimodalExtractor]
    DL --> RAG[Retrieve Historical RAG Evidence]
    RAG --> CheckLLM{Is Gemini LLM Configured?}
    
    %% LLM Path
    CheckLLM -- Yes --> LLM[Build Structured Prompt with User Flags & RAG Evidence]
    LLM --> Gemini[Query Gemini 3.1 Flash Lite using Pydantic Validation]
    Gemini --> LLMOk{Does LLM Call Succeed?}
    LLMOk -- Yes --> OutputLLM[Format LLM Routing Decision]
    
    %% Heuristics Path
    CheckLLM -- No --> Heuristics[Run Heuristic Fallback Engine]
    LLMOk -- No --> Heuristics
    
    Heuristics --> OTP{Is OTP / Verification Code Pattern?}
    OTP -- Yes --> SetNotify1[Action: notify / Type: otp or security_alert]
    OTP -- No --> Security{Is Account Security Alert?}
    Security -- Yes --> SetNotify2[Action: notify / Type: security_alert]
    Security -- No --> GroupMention{Is User @mentioned in Group?}
    GroupMention -- Yes --> SetNotify3[Action: notify / Type: group_mention]
    GroupMention -- No --> RAGCheck{Is Similar Historical Message Found?}
    
    RAGCheck -- Yes --> RAGSpam{Was Historical Message Muted/Reported?}
    RAGSpam -- Yes --> SetMute1[Action: mute / Type: spam]
    RAGSpam -- No --> RAGReplied{Did User Reply to Historical Message?}
    RAGReplied -- Yes --> SetNotify4[Action: notify / Type: personal_direct]
    RAGReplied -- No --> BusinessCheck
    RAGCheck -- No --> BusinessCheck
    
    BusinessCheck{Is Business Chat & Promotions Muted/Opted-out?}
    BusinessCheck -- Yes --> SetMute2[Action: mute / Type: marketing]
    BusinessCheck -- No --> GroupMute{Is Group Chat & Group Muted?}
    GroupMute -- Yes --> SetMute3[Action: mute / Type: group_chat]
    GroupMute -- No --> ConvType{Check Conversation Type}
    
    ConvType -- Personal --> SetNotify5[Action: notify / Type: personal_direct]
    ConvType -- Group --> SetDigest1[Action: digest / Type: group_chat]
    ConvType -- Business/System --> SetDigest2[Action: digest / Type: other/system_update]
    
    SetNotify1 --> Formatter[Output Formatter: Round confidence, check nulls]
    SetNotify2 --> Formatter
    SetNotify3 --> Formatter
    SetNotify4 --> Formatter
    SetNotify5 --> Formatter
    SetMute1 --> Formatter
    SetMute2 --> Formatter
    SetMute3 --> Formatter
    SetDigest1 --> Formatter
    SetDigest2 --> Formatter
    OutputLLM --> Formatter
    
    Formatter --> Save([Write to output.csv])
```

---

## 2. Detailed Component Breakdown

* **DataLoader (`src/data_loader.py`)**: Loads CSV files, normalises IDs, parses timestamps, and performs sanity and media audits.
* **MultimodalExtractor (`src/multimodal.py`)**: Performs OCR (pytesseract) on images and transcribes audio (whisper) with local JSON caching.
* **MessageRetriever (`src/retriever.py`)**: Matches user message history via semantic embeddings (cosine similarity) or falls back to TF-IDF.
* **MessageRouter (`src/router.py`)**: Employs Gemini structured output via Pydantic model (`LLMRoutingDecision`) with a heuristics fallback parser.

### Core Routing Decision Matrix

| Scenario / Pattern | Action | Message Type | Evidence | Confidence | Description |
|---|---|---|---|---|---|
| OTP / Verification Codes | `notify` | `otp` | `none` | `0.95` | Critical codes required for user login. |
| Security Alerts | `notify` | `security_alert` | `none` | `0.90` | Alerts about password changes or logins. |
| Direct Chats | `notify` | `personal_direct` | RAG match | `0.80` | Direct conversation between two users. |
| @Mention in Group Chat | `notify` | `group_mention` | `none` | `0.90` | Explicit direct mention inside group chat. |
| Similar to Muted/Reported | `mute` | `spam` | Msg ID | `0.85-0.95` | Message is similar to user-reported spam. |
| Promotions (Opted-out) | `mute` | `marketing` | `none` | `0.90` | Marketing from businesses when opted-out. |
| Muted Group Chat | `mute` | `group_chat` | `none` | `0.85` | Chat from a muted group without mention. |
| Normal Group Chat | `digest` | `group_chat` | `none` | `0.75` | Standard group messaging to batch. |
| Event Reminders | `digest` | `event_reminder` | `none` | `0.80` | Reminders, deadline updates, scheduling. |

---

## 3. File & Output Specifications

Input and history datasets are in the `dataset/` folder. Please refer to [`problem_statement.md`](./problem_statement.md) for full descriptions.

### Output Format (`dataset/output.csv`)
The final predictions file must contain:
* Exactly one row per entry in `dataset/messages.csv`.
* Columns: `message_id`, `action`, `message_type`, `reason`, `confidence`, `evidence_message_ids`.

---

## 4. Setup Guide

### 1. Install System Prerequisites
Install system requirements for multimodal decoding:
* **Tesseract OCR**: macOS `brew install tesseract` \| Linux `sudo apt-get install tesseract-ocr`
* **FFmpeg**: macOS `brew install ffmpeg` \| Linux `sudo apt-get install ffmpeg`

### 2. Installation
Set up a virtual environment and install dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. API Keys
Add your API key to a `.env` file:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```
> [!NOTE]
> If no key is set, the system falls back to the local TF-IDF retriever and regex heuristic rules.

---

## 5. Execution & Validation

### Run Pipeline
Enriches inputs, queries RAG context, performs routing, and writes to `dataset/output.csv`:
```bash
python3 code/main.py
```

### Run Validator
Audits predictions file structure, alignment, limits, and categories:
```bash
python3 evaluate.py
```

# End of Multimodal Message Notification Router Documentation

