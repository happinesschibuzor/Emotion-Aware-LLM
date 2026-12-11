
import json

import requests
import streamlit as st

from chat_utils import parse_response, SYSTEM_PROMPT


# =========================================================
# 1. CONFIGURATION
# =========================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "emotion-aware-chatbot"

# =========================================================
# 2. STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Emotion-Aware Chatbot",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Emotion-Aware Chatbot")

st.caption(
    "Powered by your fine-tuned Llama 3.2 3B model"
)


# =========================================================
# 3. SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================================
# 4. RESPONSE PARSER
# =========================================================

# =========================================================
# 5. OLLAMA STREAMING API
# =========================================================

def get_model_response(messages, response_placeholder):

    payload = {
        "model": MODEL_NAME,

        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            *messages
        ],

        "format": "json",

        "stream": True,

        "options": {
            "temperature": 0.4,
            "top_p": 0.8,
            "num_predict": 180,
            "repeat_penalty": 1.2,
            "repeat_last_n": 128
        }
    }

    full_response = ""

    try:

        with requests.post(
            OLLAMA_URL,
            json=payload,
            stream=True,
            timeout=(10, 300)
        ) as response:

            response.raise_for_status()

            for line in response.iter_lines(
                decode_unicode=True
            ):

                if not line:
                    continue

                try:
                    chunk = json.loads(line)

                except json.JSONDecodeError:
                    continue

                message = chunk.get("message", {})

                content = message.get("content", "")

                if content:

                    full_response += content

                    # Display incoming JSON tokens as they arrive
                    response_placeholder.code(
                        full_response,
                        language="json"
                    )

                if chunk.get("error"):
                    st.error(chunk["error"])
                    return None

                if chunk.get("done", False):
                    break

        if not full_response.strip():

            st.error("Ollama returned an empty response.")

            return None

        return full_response.strip()

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to Ollama. "
            "Make sure Ollama is running."
        )

    except requests.exceptions.Timeout:

        st.error(
            "The model took too long to respond."
        )

    except requests.exceptions.HTTPError as error:

        st.error(f"Ollama HTTP error: {error}")

        if error.response is not None:
            st.code(error.response.text)

    except requests.exceptions.RequestException as error:

        st.error(f"Request failed: {error}")

    return None


# =========================================================
# 6. DISPLAY ASSISTANT RESPONSE
# =========================================================

def display_assistant_response(response_text):

    parsed = parse_response(response_text)

    if not parsed:

        st.warning("The model returned an empty response.")

        return

    # Display conversational response
    assistant_response = parsed.get(
        "response",
        response_text
    )

    st.markdown(assistant_response)

    # Display emotion analysis
    analysis_fields = [
        "emotion",
        "intent",
        "sentiment",
        "tone"
    ]

    available_fields = {
        key: parsed[key]
        for key in analysis_fields
        if key in parsed
    }

    if available_fields:

        with st.expander("View Emotion Analysis"):

            for key, value in available_fields.items():

                st.write(
                    f"**{key.capitalize()}:** {value}"
                )


# =========================================================
# 7. DISPLAY CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "assistant":

            display_assistant_response(
                message["content"]
            )

        else:

            st.markdown(message["content"])


# =========================================================
# 8. USER INPUT
# =========================================================

user_input = st.chat_input(
    "How are you feeling today?"
)

if user_input:

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Display user message
    with st.chat_message("user"):

        st.markdown(user_input)

    # Generate assistant response
    with st.chat_message("assistant"):

        response_placeholder = st.empty()

        with st.spinner("Analyzing your message..."):

            response_text = get_model_response(
                st.session_state.messages,
                response_placeholder
            )

        if response_text:

            # Save raw JSON for conversation context
            st.session_state.messages.append({
                "role": "assistant",
                "content": response_text
            })

            # Replace streamed JSON with formatted response
            response_placeholder.empty()

            display_assistant_response(response_text)


# =========================================================
# 9. SIDEBAR
# =========================================================

with st.sidebar:

    st.subheader("About")

    st.write(
        """
        An emotion-aware conversational AI assistant
        powered by a fine-tuned Llama 3.2 3B model.

        It analyzes emotional context and generates
        concise, empathetic responses.
        """
    )

    st.divider()

    st.subheader("Model Information")

    st.write(f"**Model:** {MODEL_NAME}")
    st.write("**Runtime:** Ollama")
    st.write("**Output:** Structured JSON")
    st.write("**Streaming:** Enabled")

    st.divider()

    if st.button(
        "Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()
