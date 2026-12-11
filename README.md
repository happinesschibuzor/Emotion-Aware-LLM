# Emotion-Aware Conversational AI

## Overview

Emotion-Aware-LLM is a conversational assistant that detects a user's emotional
state, identifies intent and sentiment, selects a response tone, and generates
a concise empathetic reply. The system combines LoRA/QLoRA fine-tuning with a
local Ollama runtime and a Streamlit chat interface.

The application requests structured JSON from the model and separates the
user-facing response from the emotion-analysis fields displayed in the Streamlit
interface.

## Features

- Emotion, intent, sentiment, and tone analysis.
- Empathetic conversational responses constrained to 1-3 sentences.
- Streaming Ollama responses in the Streamlit interface.
- Structured JSON output with Markdown-fence and embedded-JSON recovery.
- Session-based conversation history with a clear-conversation control.
- Local evaluation cases and quality thresholds.
- Unit tests for the response parser.
- Ollama model configuration through a Modelfile.

## Intended Output

```json
{
  "emotion": "sadness",
  "intent": "seeking_support",
  "sentiment": "negative",
  "tone": "empathetic",
  "response": "I'm sorry you're going through this. Would you like to talk about it?"
}
```

This is an output example, not a measured model result.

## Dataset

The fine-tuning notebook uses the Hugging Face dataset
[WhissleAI/daily_dialog_meta](https://huggingface.co/datasets/WhissleAI/daily_dialog_meta).

Important dataset fields include:

| Field | Use |
|---|---|
| `instruction` | User or conversational instruction used as the chat input |
| `input` | Additional input context |
| `original_response` | Original reference response |
| `emotion` | Emotion metadata |
| `intent` | Intent metadata |
| `conversation_id` | Conversation grouping metadata |
| `basic_llm_response` | Baseline model response |
| `meta_aware_response` | Emotion-aware target response used for fine-tuning |

The dataset and license are governed by its Hugging Face host. Review the dataset
terms before redistribution or commercial use.

## Training Pipeline

The training workflow is contained in
[`emotion-aware-llm-finetuning.ipynb`](./emotion-aware-llm-finetuning.ipynb).

1. Install Unsloth dependencies in Google Colab.
2. Load `unsloth/Llama-3.2-3B-Instruct` in 4-bit mode.
3. Attach LoRA adapters to projection and feed-forward modules.
4. Download `WhissleAI/daily_dialog_meta`.
5. Format conversations with the Llama 3.1 chat template.
6. Add the EOS token to formatted training examples.
7. Train with `SFTTrainer` for 60 configured steps.
8. Save LoRA model and tokenizer artifacts locally.
9. Export a quantized GGUF model using the `q4_k_m` method.

The notebook's training defaults include:

| Setting | Value |
|---|---|
| Maximum sequence length | 2,048 |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| LoRA dropout | 0 |
| Batch size | 2 |
| Gradient accumulation | 4 |
| Learning rate | `2e-4` |
| Warmup steps | 5 |
| Training steps | 60 |
| Random seed | 3407 |
| Quantization | Q4_K_M |

These values are notebook defaults and may need adjustment for larger datasets,
other GPU memory limits, or longer training runs.

## Project Structure

```text
Emotion-Aware-LLM/
├── app.py                                     Streamlit chat application
├── chat_utils.py                              Shared prompt and JSON parser
├── evaluate.py                                Ollama command-line evaluator
├── emotion-aware-llm-finetuning.ipynb        Fine-tuning and GGUF export notebook
├── Modelfile                                  Ollama model configuration
├── requirements.txt                           Application dependencies
├── models/
│   └── Llama-3.2-3B-Instruct.Q4_K_M.gguf     Base/quantized model file
├── tests/
│   └── test_chat_utils.py                    Parser unit tests
├── README.md                                  Project documentation
└── .gitignore                                 Repository exclusions
```

Large model, virtual environment, cache, training output, and IDE files are
excluded by `.gitignore`. The GGUF file is therefore intentionally not expected
to be uploaded by default.

## Runtime Architecture

```text
Streamlit (app.py)
  -> HTTP chat request
Ollama API (localhost:11434)
  -> emotion-aware-chatbot
  -> JSON or streaming JSON tokens
Shared parser (chat_utils.py)
  -> conversational response
  -> emotion / intent / sentiment / tone
Streamlit chat and analysis expander
```

### `app.py`

The Streamlit application:

- Starts a model chat with system and session messages.
- Sends JSON-formatted requests to Ollama.
- Streams model tokens through `st.empty()`.
- Stores raw assistant JSON in Streamlit session state.
- Replaces the streamed JSON with a formatted response after generation.
- Displays emotion metadata in an expandable panel.
- Handles connection, timeout, HTTP, and invalid-response failures.
- Provides a sidebar clear-conversation button.

### `chat_utils.py`

The shared module centralizes the generation prompt and response parser. The
parser:

- Rejects missing or non-string responses.
- Removes optional Markdown JSON fences.
- Parses normal JSON objects.
- Recovers an embedded JSON object from extra text.
- Falls back to a plain-text response object.

### `evaluate.py`

The evaluator sends eight curated holdout messages to Ollama and reports:

- JSON validity.
- Presence of all required fields.
- Presence of a non-empty conversational response.
- Exact normalized accuracy for emotion, intent, sentiment, and tone.
- Mean field accuracy.
- Mean latency.
- Raw model content and errors.

Custom cases may be supplied as a JSON array:

```json
[
  {
    "message": "I am excited about starting my new job.",
    "emotion": "joy",
    "intent": "sharing_good_news",
    "sentiment": "positive",
    "tone": "warm"
  }
]
```

## Requirements

- Windows is the documented environment.
- Python 3.10 or later is recommended.
- Ollama installed and available on `localhost:11434`.
- A sufficiently large GGUF model runtime.
- Streamlit and Requests Python packages.

The current application dependency file is:

```text
streamlit
requests
```

The fine-tuning notebook additionally requires Google Colab, Unsloth,
Transformers, Datasets, PEFT, TRL, and a compatible CUDA GPU.

## Local Setup

### 1. Create a virtual environment

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Start Ollama

Start the Ollama service and verify it responds:

```powershell
curl.exe http://localhost:11434/api/tags
```

### 3. Create the Ollama model

From the repository root:

```powershell
ollama create emotion-aware-chatbot -f Modelfile
```

The Modelfile uses `models/Llama-3.2-3B-Instruct.Q4_K_M.gguf` and sets:

- Temperature: `0.7`
- Context window: `2,048`
- Top-p: `0.9`

The Streamlit application uses a lower temperature of `0.4`, top-p `0.8`, and
additional repetition controls for generation consistency.

### 4. Run the application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open the URL printed by Streamlit, normally `http://localhost:8501`.

## Evaluation

Run the live Ollama holdout suite:

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

Run with custom cases:

```powershell
.\.venv\Scripts\python.exe evaluate.py --cases evaluation_cases.json
```

Enforce minimum quality thresholds:

```powershell
.\.venv\Scripts\python.exe evaluate.py --min-json-validity 1.0 --min-field-accuracy 0.7
```

The command exits with status `1` if JSON validity or mean field accuracy falls
below the supplied threshold.

### Example Baseline

A local evaluation of the eight built-in cases produced:

| Metric | Result |
|---|---:|
| JSON validity | 100% |
| Required-field presence | 50% |
| Response presence | 37.5% |
| Emotion accuracy | 25% |
| Intent accuracy | 0% |
| Sentiment accuracy | 37.5% |
| Tone accuracy | 0% |
| Mean field accuracy | 15.625% |
| Mean latency | 4.79 seconds |

These are baseline measurements for the curated local cases and are not a
comprehensive benchmark. Accuracy should improve through better training data,
prompt constraints, label normalization, and a larger holdout set.

## Tests

Run parser unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover plain JSON, fenced JSON, plain-text fallback, empty input,
non-string input, and JSON embedded in surrounding text.

## Fine-Tuning Notes

- Training is performed in a CUDA-enabled Google Colab environment.
- The notebook loads the model in 4-bit mode.
- LoRA adapters reduce trainable parameters and memory requirements.
- Generated GGUF output can be copied into `models/`.
- Retraining should use a real held-out split rather than evaluating on training
  examples.
- Emotion, intent, tone, and sentiment labels should be normalized consistently
  before final accuracy reporting.

## Known Limitations

- The evaluator uses exact label matching after basic normalization.
- Emotion and intent taxonomies can be subjective and ambiguous.
- The current holdout set is small and not statistically representative.
- Streaming JSON may temporarily be malformed until generation completes.
- The app does not persist conversations after a page restart.
- The model may emit empty fields or unsupported emotional labels.
- Local Ollama must be running before the Streamlit app can generate responses.
- The GGUF model file is not available by Git unless it is explicitly added.

## Security and Privacy

Messages are sent to the local Ollama API at `localhost:11434`. Do not add API
keys, credentials, private conversations, or proprietary datasets to source
files or notebooks. Use environment variables and a secrets mechanism for
sensitive deployment configuration.

## Future Improvements

- Add a reproducible train/validation/test split.
- Add per-label precision, recall, F1, and confusion matrices.
- Expand the evaluation dataset and normalize label taxonomies.
- Add schema validation for every generated field.
- Add retry and fallback logic for malformed model responses.
- Persist conversation history securely.
- Add deployment-level health checks and monitoring.
- Add CI tests and evaluation threshold checks.
- Optimize quantization and generation parameters.

## Disclaimer

This project is for research and educational purposes. Model predictions may
not accurately reflect a person's emotional state and must not replace qualified
mental-health, medical, or crisis support.