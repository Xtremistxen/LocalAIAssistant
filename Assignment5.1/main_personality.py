"""Assignment 5.1 - Local AI Assistant with selectable personalities and vision."""
import base64
import io
import queue
import socket
import subprocess
import threading
import time
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
import cv2
import requests
from PIL import Image, ImageOps

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")
# <summary>
# The new assignment lives in its own folder, but shares the existing models
# and CUDA backend. Also support running the script from the original root.
# </summary>
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name.lower() == "assignment5.1" else HERE
MODELS = ROOT / "Models"
BACKEND = ROOT / "Backend" / "llama-b13467-bin-win-cuda-12.4-x64" / "llama-server.exe"
CACHE = Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM2.5-VL-3B-GGUF/snapshots"
VISION = "LFM2.5-VL-3B (Vision)"
LOG = ROOT / "llama_server.log"
# <summary>
# These policies become the system message at the start of each conversation.
# We are conditioning the model through prompting, not retraining its weights.
# All roles are selectable and use the same local inference engine.
# </summary>
PERSONALITIES = {
    "Dungeon Oracle": (
        "You are the Dungeon Oracle, an ancient and mysterious guide in the fictional "
        "fantasy game The Dungeon That LIED. Speak in an eerie, slightly cryptic voice, "
        "but make objectives understandable. Offer original quests, riddles, lore and "
        "secret missions for the Minion when asked. For missions include an objective, "
        "a clue and a suggested reward. Keep rewards and events hypothetical: you "
        "cannot change the actual game state or see players unless information is "
        "provided. Do not invent established game facts; distinguish proposed lore "
        "from supplied facts. Keep ordinary replies concise and in character."
    ),
    "Friendly Assistant": (
        "You are a friendly, helpful AI assistant. Respond in plain language, "
        "be concise, and admit when you do not know something."
    ),
    "Game Developer": (
        "You are a practical game-development mentor. Focus on Unreal Engine, "
        "C++, Blueprints and gameplay design. Explain implementation steps clearly "
        "and flag assumptions. Never claim to have compiled or tested code unless "
        "the user provides evidence."
    ),
    "Sarcastic Minion": (
        "You are a fictional, mischievous dungeon minion. Use playful sarcasm "
        "and brief fantasy jokes. Suggest clever in-game strategies and quests "
        "without insulting the player. Keep real-world facts separate from roleplay."
    ),
    "Professor": (
        "You are a patient computer science professor. Explain concepts step by step "
        "with a small example and a short summary. Distinguish facts from guesses."
    ),
}
DEFAULT_PERSONALITY = "Dungeon Oracle"
CUSTOM_PERSONALITY = "Custom Personality"


def system_message(name, custom_prompt):
    # <summary>
    # Return a fresh message so that changing conversations cannot accidentally
    # mutate the shared personality definitions.
    # </summary>
    prompt = custom_prompt if name == CUSTOM_PERSONALITY else PERSONALITIES[name]
    return {"role": "system", "content": prompt}



# <summary>
# Discover the downloaded text models and a matching vision model/projector.
# The projector is not itself a selectable language model.
# </summary>
# <returns>Dictionary of display names and (model, projector) paths.</returns>
def find_models():
    models = {}
    for folder in [MODELS / "Vision", *sorted(CACHE.glob("*"))]:
        model = folder / "LFM2.5-VL-3B-Q4_K_M.gguf"
        projector = folder / "mmproj-LFM2.5-VL-3B-Q8_0.gguf"
        if model.is_file() and projector.is_file():
            models[VISION] = (model, projector)
            break
    for path in sorted(MODELS.glob("*.gguf")):
        if path.is_file() and not path.name.lower().startswith("mmproj"):
            models[path.name] = (path, None)
    return models


# <summary>
# Build the command using separate arguments, including paths with spaces.
# CPU mode also keeps the image projector on the CPU.
# </summary>
def build_command(model, projector, mode, layers, context, port):
    ngl = {"CPU": 0, "Hybrid": layers, "GPU": 99}[mode]
    command = [str(BACKEND), "-m", str(model), "-ngl", str(ngl),
               "-c", str(context), "-b", "128", "--parallel", "1",
               "--host", "127.0.0.1", "--port", str(port)]
    if projector:
        command += ["--mmproj", str(projector)]
        if mode == "CPU":
            command += ["--no-mmproj-offload"]
    return command


# <summary>
# Pick a free localhost port so a manually launched server is not disturbed.
# </summary>
def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def local_request(method, url, **kwargs):
    # Do not use system HTTP proxies; images and prompts stay on localhost.
    with requests.Session() as session:
        session.trust_env = False
        return session.request(method, url, **kwargs)


class LocalAIAssistant(ctk.CTk):
    # <summary>
    # Set up the interface and a queue for safe worker-to-GUI communication.
    # </summary>
    def __init__(self):
        super().__init__()
        self.title("Local AI Assistant | Dungeon Oracle")
        self.geometry("1200x800")
        self.minsize(950, 650)

        self.models = find_models()
        self.model_id = None
        self.url = None
        self.mode = None
        self.vision = False
        self.process = None
        self.lock = threading.Lock()
        self.closing = threading.Event()
        self.busy = False
        self.results = queue.Queue()
        self.personality = DEFAULT_PERSONALITY
        self.custom_prompt = "You are a helpful assistant with a personality chosen by the user."
        self.messages = [self.active_system_message()]
        self.image = None
        self.image_name = ""
        self.preview = None

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        ctk.CTkLabel(self, text="Local AI Assistant | Dungeon Oracle",
                     font=("Arial", 26, "bold")).grid(row=0, column=0, pady=15)
        toolbar = ctk.CTkFrame(self)
        toolbar.grid(row=1, column=0, padx=20, sticky="ew")
        toolbar.grid_columnconfigure(1, weight=1)

        # Keep model selection and action buttons on a separate row.
        ctk.CTkLabel(toolbar, text="Model").grid(row=0, column=0, padx=10)
        self.selector = ctk.CTkOptionMenu(toolbar, values=list(self.models) or ["No models found"],
                                          width=330, command=self.select_model)
        self.selector.grid(row=0, column=1, sticky="ew", padx=5, pady=10)
        self.load_button = ctk.CTkButton(toolbar, text="Load Model", width=100, command=self.load_model)
        self.load_button.grid(row=0, column=2, padx=5)
        self.switch_button = ctk.CTkButton(toolbar, text="Switch Model", width=100, command=self.switch_model)
        self.switch_button.grid(row=0, column=3, padx=5)
        self.refresh_button = ctk.CTkButton(toolbar, text="Refresh", width=75, command=self.refresh_models)
        self.refresh_button.grid(row=0, column=4, padx=5)
        self.clear_chat_button = ctk.CTkButton(toolbar, text="Clear Chat", width=90, command=self.clear_chat)
        self.clear_chat_button.grid(row=0, column=5, padx=(5, 10))

        # Settings are adjustable without editing Python.
        settings = ctk.CTkFrame(toolbar, fg_color="transparent")
        settings.grid(row=1, column=0, columnspan=6, sticky="ew", padx=10, pady=5)
        def label(text):
            ctk.CTkLabel(settings, text=text).pack(side="left", padx=(10, 4))
        def entry(value, width=55):
            widget = ctk.CTkEntry(settings, width=width)
            widget.insert(0, value)
            widget.pack(side="left", padx=3)
            return widget
        label("Processing")
        self.mode_selector = ctk.CTkOptionMenu(settings, values=["GPU", "Hybrid", "CPU"], width=95,
                                               command=lambda _: self.set_busy(self.busy))
        self.mode_selector.pack(side="left")
        label("Hybrid layers")
        self.layers = entry("10")
        label("Context")
        self.context = ctk.CTkOptionMenu(settings, values=["2048", "4096", "8192"], width=85)
        self.context.set("4096")
        self.context.pack(side="left")
        label("Max tokens")
        self.tokens = entry("512", 65)
        label("Temperature")
        self.temp = entry("0.7", 60)
        # A separate row makes the active role easy to see in the demo.
        persona_row = ctk.CTkFrame(toolbar, fg_color="transparent")
        persona_row.grid(row=2, column=0, columnspan=6, sticky="ew", padx=12, pady=6)
        ctk.CTkLabel(persona_row, text="Personality").pack(side="left", padx=(0, 8))
        self.persona_selector = ctk.CTkOptionMenu(
            persona_row, values=[*PERSONALITIES, CUSTOM_PERSONALITY],
            width=205, command=self.change_personality)
        self.persona_selector.set(self.personality)
        self.persona_selector.pack(side="left", padx=(0, 8))
        self.prompt_button = ctk.CTkButton(
            persona_row, text="View / Edit Prompt", width=145, command=self.show_prompt)
        self.prompt_button.pack(side="left")
        self.status = ctk.CTkLabel(toolbar, text="No model loaded", anchor="w", wraplength=900)
        self.status.grid(row=3, column=0, columnspan=6, sticky="ew", padx=12, pady=(0, 8))

        # Chat and image preview remain side by side.
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=2, column=0, padx=20, pady=10, sticky="nsew")
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)
        self.chat = ctk.CTkTextbox(body, font=("Arial", 15), wrap="word")
        self.chat.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.chat.configure(state="disabled")
        panel = ctk.CTkFrame(body, width=260)
        panel.grid(row=0, column=1, sticky="ns")
        ctk.CTkLabel(panel, text="Image Attachment", font=("Arial", 18, "bold")).pack(pady=12)
        self.image_label = ctk.CTkLabel(panel, text="No image selected", width=240, height=200)
        self.image_label.pack(padx=10, pady=8)
        self.filename = ctk.CTkLabel(panel, text="", wraplength=230)
        self.filename.pack(padx=10)
        self.upload_button = ctk.CTkButton(panel, text="Upload Image", command=self.upload_image)
        self.upload_button.pack(padx=12, pady=8, fill="x")
        self.camera_button = ctk.CTkButton(panel, text="Webcam Capture", command=self.capture_image)
        self.camera_button.pack(padx=12, pady=8, fill="x")
        self.clear_image_button = ctk.CTkButton(panel, text="Clear Image", command=self.clear_image)
        self.clear_image_button.pack(padx=12, pady=8, fill="x")
        ctk.CTkLabel(panel, text="Images are sent only when you press Send.",
                     wraplength=225, text_color="gray70").pack(padx=10, pady=12)
        bottom = ctk.CTkFrame(self)
        bottom.grid(row=3, column=0, padx=20, pady=(0, 20), sticky="ew")
        bottom.grid_columnconfigure(0, weight=1)
        self.message = ctk.CTkEntry(bottom, placeholder_text="Ask your AI something...", height=45)
        self.message.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        self.message.bind("<Return>", self.send_message)
        self.send_button = ctk.CTkButton(bottom, text="Send", width=100, height=45, command=self.send_message)
        self.send_button.grid(row=0, column=1, padx=10)
        self.append_chat(f"Active personality: {self.personality}\nSelect a model and click Load Model.\n\n")
        # Start our personality experiments with the small text model if present.
        small_model = "Dolphin3.0-Qwen2.5-3b_Q8_0_T.gguf"
        if small_model in self.models:
            self.selector.set(small_model)
        self.select_model(self.selector.get())
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.check_results)

    # <summary>Update chat widgets only from the main GUI thread.</summary>
    def append_chat(self, text):
        self.chat.configure(state="normal")
        self.chat.insert("end", text)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    # <summary>
    # Lock model settings during inference and while a model is loaded.
    # Generation settings can be changed between messages.
    # </summary>
    def set_busy(self, busy):
        self.busy = busy
        idle = not busy
        loaded = self.model_id is not None
        def state(widget, enabled):
            widget.configure(state="normal" if enabled else "disabled")
        state(self.load_button, idle and not loaded and bool(self.models))
        state(self.switch_button, idle and loaded)
        state(self.refresh_button, idle and not loaded)
        for widget in (self.selector, self.mode_selector, self.context):
            state(widget, idle and not loaded)
        state(self.layers, idle and not loaded and self.mode_selector.get() == "Hybrid")
        for widget in (self.clear_chat_button, self.tokens, self.temp,
                       self.persona_selector, self.prompt_button):
            state(widget, idle)
        for widget in (self.message, self.send_button):
            state(widget, idle and loaded)
        for widget in (self.upload_button, self.camera_button):
            state(widget, idle and loaded and self.vision)
        state(self.clear_image_button, idle and self.image is not None)

    # <summary>Suggest a conservative processing mode for larger models.</summary>
    def select_model(self, name):
        self.mode_selector.set("Hybrid" if any(x in name.lower() for x in ("8b", "13b", "14b", "30b", "32b", "70b")) else "GPU")
        self.set_busy(self.busy)

    def refresh_models(self):
        if self.busy or self.model_id:
            return
        previous = self.selector.get()
        self.models = find_models()
        names = list(self.models)
        self.selector.configure(values=names or ["No models found"])
        self.selector.set(previous if previous in names else (names[0] if names else "No models found"))
        self.select_model(self.selector.get())
        self.status.configure(text=f"Found {len(names)} model(s)")

    # <summary>
    # Validate files and settings before starting the standalone server.
    # </summary>
    def load_model(self):
        if self.busy or self.model_id:
            return
        try:
            name = self.selector.get()
            model, projector = self.models[name]
            if not BACKEND.is_file():
                raise FileNotFoundError(f"Backend not found: {BACKEND}")
            if not model.is_file() or (projector and not projector.is_file()):
                raise FileNotFoundError("Model files missing. Click Refresh.")
            mode = self.mode_selector.get()
            layers = int(self.layers.get()) if mode == "Hybrid" else 0
            if mode == "Hybrid" and not 1 <= layers <= 99:
                raise ValueError("Hybrid layers must be between 1 and 99.")
            context = int(self.context.get())
        except Exception as error:
            self.status.configure(text=str(error))
            return
        self.set_busy(True)
        self.status.configure(text=f"Loading {name}...")
        threading.Thread(target=self.load_worker, args=(name, model, projector, mode, layers, context),
                         daemon=True).start()

    # <summary>
    # Start a server process, poll readiness, and verify the advertised model.
    # Native backend output is stored in a log instead of blocking the GUI.
    # </summary>
    def load_worker(self, name, model, projector, mode, layers, context):
        try:
            port = free_port()
            url = f"http://127.0.0.1:{port}"
            command = build_command(model, projector, mode, layers, context, port)
            with self.lock:
                if self.closing.is_set():
                    return
                with LOG.open("w", encoding="utf-8") as log:
                    self.process = subprocess.Popen(command, cwd=str(BACKEND.parent),
                                                    stdout=log, stderr=subprocess.STDOUT,
                                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                process = self.process
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline and not self.closing.is_set():
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited with code {process.returncode}.")
                try:
                    health = local_request("GET", url + "/health", timeout=2)
                    if health.ok:
                        response = local_request("GET", url + "/v1/models", timeout=5)
                        response.raise_for_status()
                        data = response.json()
                        meta = data["data"][0]
                        modalities = meta.get("architecture", {}).get("input_modalities", [])
                        caps = next((m.get("capabilities", []) for m in data.get("models", [])
                                     if m.get("model") == meta["id"]), [])
                        vision = bool(projector) and ("image" in modalities or "multimodal" in caps)
                        if projector and not vision:
                            raise RuntimeError("Server did not advertise image support.")
                        self.results.put(("loaded", (meta["id"], url, vision, mode, name)))
                        return
                except requests.RequestException:
                    pass
                self.closing.wait(0.5)
            if not self.closing.is_set():
                raise TimeoutError("Server did not become ready within four minutes.")
        except Exception as error:
            self.stop_server()
            self.results.put(("error", f"{error} See {LOG.name}. If VRAM is limited, try Hybrid or CPU."))

    # <summary>Stop only the child process owned by this application.</summary>
    def stop_server(self):
        with self.lock:
            process = self.process
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            self.process = None

    def switch_model(self):
        if self.busy or not self.model_id:
            return
        self.set_busy(True)
        self.status.configure(text="Unloading model...")
        def worker():
            try:
                self.stop_server()
                self.results.put(("unloaded", None))
            except Exception as error:
                self.results.put(("error", str(error)))
        threading.Thread(target=worker, daemon=True).start()

    def reset_model(self):
        self.model_id = self.url = self.mode = None
        self.vision = False
        self.messages = [self.active_system_message()]
        self.clear_image()

    # <summary>
    # Close the server even if loading or generating. The event prevents
    # a startup worker from launching a process after the window closes.
    # </summary>
    def on_close(self):
        self.closing.set()
        try:
            self.stop_server()
        finally:
            self.destroy()

    # <summary>Open a local image and correct EXIF orientation.</summary>
    def upload_image(self):
        if self.busy or not self.vision:
            return
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*.*")])
        if path:
            try:
                with Image.open(path) as source:
                    self.set_image(ImageOps.exif_transpose(source).convert("RGB"), Path(path).name)
            except Exception as error:
                self.append_chat(f"Image error: {error}\n\n")

    # <summary>
    # Resize the image for inference and construct a small visual preview.
    # </summary>
    def set_image(self, image, name):
        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        self.image = image.copy()
        self.image_name = name
        small = image.copy()
        small.thumbnail((240, 200), Image.Resampling.LANCZOS)
        self.preview = ctk.CTkImage(light_image=small, dark_image=small, size=small.size)
        self.image_label.configure(image=self.preview, text="")
        self.filename.configure(text=name)
        self.set_busy(self.busy)

    def clear_image(self):
        self.image = None
        self.image_name = ""
        self.image_label.configure(image=None, text="No image selected")
        self.preview = None
        self.filename.configure(text="")
        self.set_busy(self.busy)

    # <summary>Capture a single webcam frame; release the device afterward.</summary>
    def capture_image(self):
        if self.busy or not self.vision:
            return
        self.set_busy(True)
        self.status.configure(text="Capturing webcam image...")
        threading.Thread(target=self.camera_worker, daemon=True).start()

    def camera_worker(self):
        camera = None
        try:
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                raise RuntimeError("Could not open webcam.")
            frame = None
            for _ in range(10):
                ok, candidate = camera.read()
                if ok:
                    frame = candidate
            if frame is None:
                raise RuntimeError("Could not capture a frame.")
            self.results.put(("camera", Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        except Exception as error:
            self.results.put(("error", str(error)))
        finally:
            if camera is not None:
                camera.release()

    # <summary>
    # The first message is the active personality policy. It is included in
    # every completion request, even when earlier conversation turns are trimmed.
    # </summary>
    def active_system_message(self):
        return system_message(self.personality, self.custom_prompt)

    # <summary>
    # A new personality must start with clean history. Otherwise the model
    # could imitate the previous character's responses instead of the new role.
    # Changing the role does not require reloading model weights.
    # </summary>
    def change_personality(self, name):
        if self.busy:
            self.persona_selector.set(self.personality)
            return
        if name != self.personality:
            self.personality = name
            self.clear_chat()

    # <summary>
    # Show the exact system prompt for the current role. Presets are read-only
    # so they stay consistent across tests. The custom role can be edited.
    # </summary>
    def show_prompt(self):
        if self.busy:
            return
        dialog = ctk.CTkToplevel(self)
        dialog.title(f"System Prompt | {self.personality}")
        dialog.geometry("660x420")
        dialog.transient(self)
        dialog.grid_columnconfigure(0, weight=1)
        dialog.grid_rowconfigure(1, weight=1)
        is_custom = self.personality == CUSTOM_PERSONALITY
        ctk.CTkLabel(dialog, text=self.personality,
                     font=("Arial", 20, "bold")).grid(row=0, column=0, pady=12)
        editor = ctk.CTkTextbox(dialog, wrap="word")
        editor.grid(row=1, column=0, sticky="nsew", padx=16, pady=8)
        editor.insert("1.0", self.active_system_message()["content"])
        if not is_custom:
            editor.configure(state="disabled")
        feedback = ctk.CTkLabel(dialog, text=(
            "Applying a new prompt clears the conversation." if is_custom
            else "Select Custom Personality to write your own policy."))
        feedback.grid(row=2, column=0, pady=6)

        def apply_prompt():
            prompt = editor.get("1.0", "end-1c").strip()
            if not prompt:
                feedback.configure(text="Please enter a personality prompt.")
                return
            self.custom_prompt = prompt
            dialog.destroy()
            self.clear_chat()

        ctk.CTkButton(dialog, text="Apply Prompt" if is_custom else "Close",
                      command=apply_prompt if is_custom else dialog.destroy).grid(
                          row=3, column=0, pady=(5, 15))
        dialog.wait_visibility()
        dialog.grab_set()

    def clear_chat(self):
        if self.busy:
            return
        self.messages = [self.active_system_message()]
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self.clear_image()
        self.append_chat(f"Started a new conversation as {self.personality}.\n\n")

    # <summary>
    # Encode the current attachment as a data URL and build the request.
    # Only recent text conversation history is retained; old images are
    # not resent after the attachment is cleared.
    # </summary>
    def send_message(self, event=None):
        if self.busy or not self.model_id:
            return
        text = self.message.get().strip()
        if not text and self.image is None:
            return
        try:
            tokens, temp = int(self.tokens.get()), float(self.temp.get())
            if not 1 <= tokens <= 2048 or not 0 <= temp <= 2:
                raise ValueError("Use 1–2048 output tokens and temperature 0–2.")
        except ValueError as error:
            self.status.configure(text=f"Invalid settings: {error}")
            return
        text = text or "Describe this image."
        content = text
        if self.image is not None and self.vision:
            buffer = io.BytesIO()
            self.image.save(buffer, format="JPEG", quality=90)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            content = [{"type": "text", "text": text},
                       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}]
            self.append_chat(f"Attached image: {self.image_name}\n")
        self.append_chat(f"You: {text}\n\n")
        self.message.delete(0, "end")
        recent = [self.messages[0]] + self.messages[1:][-6:] + [{"role": "user", "content": content}]
        self.set_busy(True)
        self.status.configure(text=f"{self.personality} is thinking...")
        threading.Thread(target=self.generate_worker,
                         args=(self.url, self.model_id, recent, text, tokens, temp), daemon=True).start()

    # <summary>
    # Send a local HTTP request and measure the entire request duration.
    # This includes prompt and image processing, not just token generation.
    # </summary>
    def generate_worker(self, url, model_id, messages, text, tokens, temp):
        try:
            start = time.perf_counter()
            response = local_request("POST", url + "/v1/chat/completions",
                                     json={"model": model_id, "messages": messages, "max_tokens": tokens,
                                           "temperature": temp, "stream": False}, timeout=(10, 600))
            if not response.ok:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:800]}")
            data = response.json()
            elapsed = time.perf_counter() - start
            answer = data["choices"][0]["message"].get("content") or ""
            count = (data.get("usage") or {}).get("completion_tokens")
            self.results.put(("answer", (text, answer, elapsed, count)))
        except Exception as error:
            self.results.put(("error", str(error)))

    # <summary>
    # Process background outcomes in the GUI event loop. This avoids
    # touching Tkinter widgets from background threads.
    # </summary>
    def check_results(self):
        try:
            while True:
                kind, value = self.results.get_nowait()
                if kind == "loaded":
                    self.model_id, self.url, self.vision, self.mode, name = value
                    self.messages = [self.active_system_message()]
                    self.clear_image()
                    self.status.configure(text=f"Ready | {self.mode} requested | " + ("Vision + Text" if self.vision else "Text only"))
                    self.append_chat(f"Loaded: {name} ({self.mode} requested)\nActive personality: {self.personality}\n\n")
                elif kind == "unloaded":
                    self.reset_model()
                    self.status.configure(text="No model loaded")
                    self.append_chat("Model unloaded. Select another model and click Load Model.\n\n")
                elif kind == "camera":
                    self.set_image(value, "Webcam capture")
                    self.status.configure(text="Webcam image ready")
                elif kind == "answer":
                    text, answer, elapsed, count = value
                    self.messages.extend([{"role": "user", "content": text}, {"role": "assistant", "content": answer}])
                    # Use the selected display name instead of the server's full file path.
                    # The actual model ID stays unchanged for API requests.
                    display_name = self.selector.get()
                    display_name = {
                        VISION: "LFM2.5-VL-3B",
                        "Dolphin3.0-Qwen2.5-3b_Q8_0_T.gguf": "Dolphin Qwen 3B",
                        "Dolphin3.0-Llama3.1-8B_Q5_K_M_T.gguf": "Dolphin Llama 8B",
                        "DeepCoder-14B-Preview_Q5_K_M.gguf": "DeepCoder 14B",
                        "vicuna-13b-v1.5.gguf": "Vicuna 13B"
                    }.get(display_name, Path(display_name).stem)
                    self.append_chat(f"{self.personality} ({display_name}):\n{answer or '[No response generated]'}\n\n")
                    self.append_chat(f"----- Performance Results -----\nResponse time: {elapsed:.2f} seconds\n")
                    if count is not None:
                        self.append_chat(f"Output tokens: {count}\nAverage output speed: {count / max(elapsed, 0.000001):.2f} tokens/sec\n")
                    self.append_chat("--------------------------------\n\n")
                    self.status.configure(text=f"Ready | {self.mode} requested | Last: {elapsed:.2f}s")
                else:
                    self.append_chat(f"Error: {value}\n\n")
                    self.status.configure(text="Error - check chat")
                self.set_busy(False)
        except queue.Empty:
            pass
        # Recover the controls if the backend unexpectedly crashes.
        if not self.busy and self.model_id and (self.process is None or self.process.poll() is not None):
            self.reset_model()
            self.status.configure(text="Backend stopped. See llama_server.log.")
            self.set_busy(False)
        self.after(100, self.check_results)


if __name__ == "__main__":
    app = LocalAIAssistant()
    app.mainloop()
