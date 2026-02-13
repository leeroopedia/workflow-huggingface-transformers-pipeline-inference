#!/usr/bin/env python3
"""Chat-style text generation using a conversational model.

Requires a model with a chat template (e.g. a fine-tuned instruct model).
For demonstration purposes this uses a small model; replace with a larger
one for higher-quality responses.
"""

from transformers import pipeline

# 1. Create a text-generation pipeline with a chat-capable model
chatbot = pipeline(
    "text-generation",
    model="HuggingFaceTB/SmolLM2-135M-Instruct",
)

# 2. Build a conversation (list of message dicts)
messages = [
    {"role": "user", "content": "What is the capital of France?"},
]

# 3. Run inference — the pipeline handles chat templating internally
results = chatbot(messages, max_new_tokens=100)

# 4. Display the assistant's reply
for item in results:
    generated = item["generated_text"]
    # The last message is the model's response
    if isinstance(generated, list):
        assistant_msg = generated[-1]
        print(f"Assistant: {assistant_msg['content']}")
    else:
        print(generated)
