
import customtkinter as ctk
from llama_cpp import Llama
import threading
import queue
import gc
import time
from pathlib import Path


# <summary>
# Set the appearance of our GUI.
# </summary>
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# <summary>
# Folder containing our downloaded GGUF models.
# </summary>
MODELS_DIR = Path(__file__).parent / "Models"


# <summary>
# Default instructions given to our AI assistant.
# </summary>
SYSTEM_MESSAGE = {
    "role": "system",
    "content": "You are a friendly, helpful AI assistant."
}


# <summary>
# Main application for our local AI assistant.
# Handles model loading, chatting, and performance measurements.
# </summary>
class LocalAIAssistant(ctk.CTk):

    # <summary>
    # Sets up the main window and all GUI controls.
    # </summary>
    def __init__(self):
        super().__init__()

        self.title("Local AI Assistant")
        self.geometry("1100x700")
        self.minsize(850, 500)

        # Keep track of the current model
        self.model = None
        self.loaded_model_name = None
        self.busy = False

        # Store our conversation history
        self.messages = [SYSTEM_MESSAGE.copy()]

        # Background threads send their results here
        self.results = queue.Queue()

        # Find our available GGUF models
        self.available_models = self.find_models()

        # Set up the main window layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Main application title
        self.header = ctk.CTkLabel(
            self,
            text="Local AI Assistant",
            font=("Arial", 26, "bold")
        )
        self.header.grid(
            row=0, column=0, pady=(20, 10)
        )

        # Toolbar for model controls
        self.toolbar = ctk.CTkFrame(self)
        self.toolbar.grid(
            row=1, column=0, padx=20, sticky="ew"
        )

        # Dropdown for selecting a GGUF model
        self.model_selector = ctk.CTkOptionMenu(
            self.toolbar,
            values=self.available_models or ["No models found"],
            width=320
        )
        self.model_selector.pack(
            side="left", padx=10, pady=10
        )

        # Load Model button
        self.load_button = ctk.CTkButton(
            self.toolbar,
            text="Load Model",
            width=110,
            command=self.load_model
        )
        self.load_button.pack(
            side="left", padx=5, pady=10
        )

        # Switch Model button
        self.switch_button = ctk.CTkButton(
            self.toolbar,
            text="Switch Model",
            width=110,
            command=self.switch_model
        )
        self.switch_button.pack(
            side="left", padx=5, pady=10
        )

        # Refresh Models button
        self.refresh_button = ctk.CTkButton(
            self.toolbar,
            text="Refresh",
            width=80,
            command=self.refresh_models
        )
        self.refresh_button.pack(
            side="left", padx=5, pady=10
        )

        # Display the current model status
        self.status = ctk.CTkLabel(
            self.toolbar,
            text="Model not loaded"
        )
        self.status.pack(
            side="left", padx=10
        )

        # Main chat display
        self.chat_box = ctk.CTkTextbox(
            self,
            font=("Arial", 15),
            wrap="word"
        )
        self.chat_box.grid(
            row=2,
            column=0,
            padx=20,
            pady=10,
            sticky="nsew"
        )

        self.chat_box.insert(
            "end",
            "Welcome to your Local AI Assistant!\n"
            "Select a GGUF model and click Load Model.\n\n"
        )
        self.chat_box.configure(state="disabled")

        # Frame for entering messages
        self.input_frame = ctk.CTkFrame(self)
        self.input_frame.grid(
            row=3,
            column=0,
            padx=20,
            pady=20,
            sticky="ew"
        )
        self.input_frame.grid_columnconfigure(0, weight=1)

        # Text field for user messages
        self.message_entry = ctk.CTkEntry(
            self.input_frame,
            placeholder_text="Ask your AI something...",
            height=45
        )
        self.message_entry.grid(
            row=0,
            column=0,
            padx=10,
            pady=10,
            sticky="ew"
        )

        # Allow Enter to send a message
        self.message_entry.bind(
            "<Return>", self.send_message
        )

        # Send button
        self.send_button = ctk.CTkButton(
            self.input_frame,
            text="Send",
            width=100,
            height=45,
            command=self.send_message
        )
        self.send_button.grid(
            row=0,
            column=1,
            padx=10,
            pady=10
        )

        # Set the initial button states
        self.set_busy(False)

        # Start checking for background results
        self.after(100, self.check_results)

    # <summary>
    # Finds all GGUF files inside the Models folder.
    # </summary>
    # <returns>
    # A sorted list of available model filenames.
    # </returns>
    def find_models(self):
        return sorted(
            file.name
            for file in MODELS_DIR.glob("*.gguf")
            if file.is_file()
        )

    # <summary>
    # Adds text to the chat window and scrolls to the bottom.
    # </summary>
    # <param name="text">
    # The message we want to display.
    # </param>
    def append_chat(self, text):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", text)
        self.chat_box.configure(state="disabled")
        self.chat_box.see("end")

    # <summary>
    # Enables or disables buttons while the AI is working.
    # Prevents multiple operations from running at once.
    # </summary>
    # <param name="busy">
    # True when the AI is working, otherwise False.
    # </param>
    def set_busy(self, busy):
        self.busy = busy

        self.load_button.configure(
            state=(
                "normal"
                if not busy
                and self.model is None
                and self.available_models
                else "disabled"
            )
        )

        self.switch_button.configure(
            state=(
                "normal"
                if not busy and self.model is not None
                else "disabled"
            )
        )

        self.refresh_button.configure(
            state="normal" if not busy else "disabled"
        )

        self.model_selector.configure(
            state=(
                "normal"
                if not busy
                and self.model is None
                and self.available_models
                else "disabled"
            )
        )

        self.send_button.configure(
            state=(
                "normal"
                if not busy and self.model is not None
                else "disabled"
            )
        )

    # <summary>
    # Refreshes the list of available GGUF models.
    # Allows new models to be added without restarting.
    # </summary>
    def refresh_models(self):
        if self.busy:
            return

        previous_selection = self.model_selector.get()

        # Scan the Models folder again
        self.available_models = self.find_models()

        self.model_selector.configure(
            values=self.available_models or ["No models found"]
        )

        # Keep the previous selection when possible
        if previous_selection in self.available_models:
            self.model_selector.set(previous_selection)
        elif self.available_models:
            self.model_selector.set(self.available_models[0])
        else:
            self.model_selector.set("No models found")

        if self.model is not None:
            self.status.configure(text="Model ready (CPU)")
        else:
            self.status.configure(
                text=f"Found {len(self.available_models)} model(s)"
            )

        self.set_busy(False)

    # <summary>
    # Starts loading the selected GGUF model.
    # Uses a background thread to keep the GUI responsive.
    # </summary>
    def load_model(self):
        if self.busy or self.model is not None:
            return

        selected_model = self.model_selector.get()

        # Make sure the selected model exists
        if selected_model not in self.available_models:
            self.status.configure(text="No valid model selected")
            return

        model_path = MODELS_DIR / selected_model

        if not model_path.is_file():
            self.status.configure(text="Model file not found")
            return

        self.set_busy(True)
        self.status.configure(text="Loading model...")

        threading.Thread(
            target=self.load_model_worker,
            args=(model_path, selected_model),
            daemon=True
        ).start()

    # <summary>
    # Loads a GGUF model using llama-cpp-python.
    # Uses CPU mode for compatibility and stability.
    # </summary>
    # <param name="model_path">
    # Full path to the GGUF model.
    # </param>
    # <param name="model_name">
    # Filename of the selected model.
    # </param>
    def load_model_worker(self, model_path, model_name):
        try:
            model = Llama(
                model_path=str(model_path),

                # Keep GPU acceleration disabled
                n_gpu_layers=0,

                # Maximum context window in tokens
                n_ctx=4096,

                # Batch size for prompt processing
                n_batch=128,

                # Disable detailed console logging
                verbose=False
            )

            self.results.put(
                ("loaded", (model, model_name))
            )

        except Exception as error:
            self.results.put(("error", str(error)))

    # <summary>
    # Unloads the current model from memory.
    # Resets the conversation for the next model.
    # </summary>
    def switch_model(self):
        if self.busy or self.model is None:
            return

        self.set_busy(True)
        self.status.configure(text="Unloading model...")

        # Remove the old model
        old_model = self.model
        self.model = None
        self.loaded_model_name = None

        del old_model
        gc.collect()

        # Start with a fresh conversation
        self.messages = [SYSTEM_MESSAGE.copy()]

        self.append_chat(
            "Model unloaded. Choose another GGUF model "
            "and click Load Model.\n\n"
        )

        self.status.configure(text="Model not loaded")
        self.set_busy(False)

    # <summary>
    # Sends the user's message to the loaded AI model.
    # Starts a background thread to generate the response.
    # </summary>
    # <param name="event">
    # Optional keyboard event when Enter is pressed.
    # </param>
    def send_message(self, event=None):
        if self.busy or self.model is None:
            return

        message = self.message_entry.get().strip()

        if not message:
            return

        # Clear the input field after sending
        self.message_entry.delete(0, "end")
        self.append_chat(f"You: {message}\n\n")

        # Save the user's message
        self.messages.append({
            "role": "user",
            "content": message
        })

        self.set_busy(True)
        self.status.configure(text="AI is thinking...")

        threading.Thread(
            target=self.generate_worker,
            daemon=True
        ).start()

    # <summary>
    # Generates an AI response and measures its performance.
    # Records response time, output tokens, and average speed.
    # </summary>
    def generate_worker(self):
        try:
            # Keep the system prompt and recent messages
            recent_messages = (
                [self.messages[0]] + self.messages[1:][-6:]
            )

            # Start the performance timer
            start_time = time.perf_counter()

            response = self.model.create_chat_completion(
                messages=recent_messages,

                # Maximum number of generated tokens
                max_tokens=512,

                # Controls randomness in the response
                temperature=0.7
            )

            # Calculate how long generation took
            elapsed_time = time.perf_counter() - start_time

            # Extract the AI's answer
            answer = (
                response["choices"][0]["message"]["content"]
                or ""
            )

            # Get the number of generated tokens
            usage = response.get("usage") or {}
            output_tokens = usage.get("completion_tokens")

            # Calculate average output speed
            tokens_per_second = None

            if output_tokens is not None and elapsed_time > 0:
                tokens_per_second = output_tokens / elapsed_time

            # Package the answer and performance results
            result = {
                "model_name": self.loaded_model_name,
                "answer": answer,
                "elapsed_time": elapsed_time,
                "output_tokens": output_tokens,
                "tokens_per_second": tokens_per_second
            }

            self.results.put(("answer", result))

        except Exception as error:
            self.results.put(("error", str(error)))

    # <summary>
    # Checks for completed background operations.
    # Displays AI responses, performance results, and errors.
    # </summary>
    def check_results(self):
        try:
            while True:
                kind, value = self.results.get_nowait()

                if kind == "loaded":
                    # Save the loaded model
                    self.model, self.loaded_model_name = value

                    self.status.configure(
                        text="Model ready (CPU)"
                    )

                    self.append_chat(
                        f"Loaded: {self.loaded_model_name}\n\n"
                    )

                    self.set_busy(False)

                elif kind == "answer":
                    # Get the response and performance results
                    model_name = value["model_name"]
                    answer = value["answer"]
                    elapsed_time = value["elapsed_time"]
                    output_tokens = value["output_tokens"]
                    tokens_per_second = value["tokens_per_second"]

                    # Save the AI's response
                    self.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                    # Display the model name and answer
                    self.append_chat(
                        f"AI ({model_name}):\n"
                        f"{answer}\n\n"
                    )

                    # Display our performance measurements
                    self.append_chat(
                        "----- Performance Results -----\n"
                        f"Response time: {elapsed_time:.2f} seconds\n"
                    )

                    if output_tokens is not None:
                        self.append_chat(
                            f"Output tokens: {output_tokens}\n"
                        )

                    if tokens_per_second is not None:
                        self.append_chat(
                            f"Average output speed: "
                            f"{tokens_per_second:.2f} tokens/sec\n"
                        )

                    self.append_chat(
                        "--------------------------------\n\n"
                    )

                    self.status.configure(
                        text=f"Ready | Last: {elapsed_time:.2f}s"
                    )

                    self.set_busy(False)

                elif kind == "error":
                    # Display any errors in the chat window
                    self.append_chat(
                        f"Error: {value}\n\n"
                    )

                    self.status.configure(
                        text="Error - check chat"
                    )

                    self.set_busy(False)

        except queue.Empty:
            pass

        # Check for new results every 100 milliseconds
        self.after(100, self.check_results)


# <summary>
# Entry point for the application.
# Creates the GUI and starts its event loop.
# </summary>
if __name__ == "__main__":
    app = LocalAIAssistant()
    app.mainloop()
