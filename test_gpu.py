
import time
from pathlib import Path
from llama_cpp import Llama

# Find our existing model inside the Models folder.
# This keeps us from having to download another model just for testing.
model_path = (
    Path(__file__).parent
    / "Models"
    / "Dolphin3.0-Qwen2.5-3b_Q8_0_T.gguf"
)

# Make sure the model actually exists before trying to load it.
if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

print("Loading model with GPU acceleration...")

# Load our local language model.
llm = Llama(
    model_path=str(model_path),

    # Setting this to -1 tells llama.cpp to offload
    # all supported model layers to our NVIDIA GPU.
    n_gpu_layers=0,

    # Keep the original benchmark settings so we can
    # compare our GPU results against our previous CPU test.
    n_ctx=1024,
    n_batch=64,

    # Show detailed information so we can confirm
    # that CUDA is actually being used.
    verbose=True
)

print("\nGPU MODEL LOADED SUCCESSFULLY!\n")

# Use the same question from our previous CPU benchmark.
prompt = (
    "Explain the difference between artificial intelligence, "
    "machine learning, and deep learning in 100 words or less."
)

# Start our timer before generating the response.
start_time = time.perf_counter()

# Send the question to our local AI model.
response = llm.create_chat_completion(
    messages=[
        {
            "role": "system",
            "content": "You are a friendly, helpful AI assistant."
        },
        {
            "role": "user",
            "content": prompt
        }
    ],

    # Keep these settings the same as our original CPU test.
    max_tokens=256,
    temperature=0.7
)

# Calculate how long the AI took to respond.
elapsed_time = time.perf_counter() - start_time

# Grab the generated answer and the number of output tokens.
answer = response["choices"][0]["message"]["content"]
tokens = response["usage"]["completion_tokens"]

# Calculate the overall response generation rate.
tokens_per_second = tokens / elapsed_time

# Display the answer and our performance results.
print("\n========== AI RESPONSE ==========\n")
print(answer)

print("\n========== GPU BENCHMARK ==========")
print(f"Response time: {elapsed_time:.2f} seconds")
print(f"Output tokens: {tokens}")
print(f"Tokens per second: {tokens_per_second:.2f}")
print("===================================")
