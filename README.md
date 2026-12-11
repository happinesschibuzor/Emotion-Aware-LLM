# Emotion-Aware Conversational AI

## Overview

This project focuses on fine-tuning a Large Language Model (LLM) to build an emotion-aware conversational AI assistant.

The model is designed to analyze user messages, identify emotional states and communication intent, and generate contextually appropriate responses.

## Objectives

- Emotion detection and classification.
- User intent identification.
- Sentiment analysis.
- Communication tone identification.
- Context-aware conversational response generation.
- Structured JSON output.

## Dataset

**Dataset:** [WhissleAI/daily_dialog_meta](https://huggingface.co/datasets/WhissleAI/daily_dialog_meta)

The dataset contains the following fields:

- `instruction`
- `input`
- `original_response`
- `emotion`
- `intent`
- `conversation_id`
- `basic_llm_response`
- `meta_aware_response`

## Model and Technologies

- Python
- Google Colab
- Hugging Face Transformers
- Hugging Face Datasets
- Unsloth
- PEFT
- LoRA / QLoRA

## Project Workflow

1. Load and inspect the dataset.
2. Prepare the system prompt and conversational examples.
3. Format the dataset using the model's chat template.
4. Fine-tune the model using parameter-efficient fine-tuning.
5. Evaluate the fine-tuned model.
6. Run inference and inspect generated responses.

## Expected Output

The assistant is designed to return structured JSON containing:

```json
{
  "emotion": "sadness",
  "intent": "seeking_support",
  "sentiment": "negative",
  "tone": "empathetic",
  "response": "I'm sorry you're going through this. Would you like to talk about it?"
}
```

*This is an illustrative output, not a measured model result.*

## Project Structure

```text
Emotion-Aware-LLM/
│
├── emotion-aware-llm-finetuning.ipynb
├── README.md
└── .gitignore
```

## Getting Started

Open the notebook in Google Colab and execute the cells in sequence.

## Future Improvements

- Improve emotion classification accuracy.
- Evaluate intent recognition.
- Implement structured output validation.
- Deploy the fine-tuned model through an API.
- Explore production inference optimization.

## Disclaimer

This project is for research and educational purposes. Model predictions may not always accurately reflect a user's emotional state.
:::