"""Final project - Dungeon Oracle, a local AI guide for an Unreal maze game."""
import base64
import io
import json
import re
import sys
import tempfile
import math
import tkinter as tk
import queue
import socket
import subprocess
import threading
import time
from pathlib import Path
from tkinter import filedialog
from game_bridge import GameBridge, quest_messages, finish_job, PORT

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
ROOT = HERE.parent if HERE.name.lower() in {"assignment4.1", "assignment5.1", "assignment6.2", "finalproject"} else HERE
MODELS = ROOT / "Models"
BACKEND = ROOT / "Backend" / "llama-b13467-bin-win-cuda-12.4-x64" / "llama-server.exe"
CACHE = Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM2.5-VL-3B-GGUF/snapshots"
VISION = "LFM2.5-VL-3B (Vision)"
LOG = ROOT / "llama_server.log"
SPEECH_WORKER = HERE / "speech_worker.py"
VOICE_PROFILES = {
    "Dungeon Oracle": (145, ("David", "Mark")),
    "Sarcastic Minion": (185, ("Mark", "David")),
    "Game Developer": (165, ("Zira", "David")),
    "Professor": (150, ("David", "Mark")),
    "Friendly Assistant": (170, ("Zira", "Hazel")),
}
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

# <summary>
# Each character portrait occupies one equal square in the AI-generated atlas.
# Coordinates are (column, row), starting at zero. The final square is unused.
# We keep the original image unchanged and only select a tile for the GUI.
# </summary>
AVATAR_ATLAS = HERE / "avatar_atlas.png"
AVATARS = {
    "Dungeon Oracle": (0, 0, "Dynamic quests, riddles and dungeon lore"),
    "Sarcastic Minion": (1, 0, "Mischief, humor and dungeon strategies"),
    "Game Developer": (2, 0, "Unreal Engine and gameplay development"),
    "Professor": (0, 1, "Explanations, examples and learning"),
    "Friendly Assistant": (1, 1, "Everyday questions and practical help"),
}


def avatar_tile(name, atlas_path=AVATAR_ATLAS):
    # <summary>
    # Use the selected personality to look up its portrait. The image is
    # opened locally and cropped in memory, so the application needs no
    # online connection after the original avatar artwork is downloaded.
    # </summary>
    column, row, _ = AVATARS[name]
    with Image.open(atlas_path) as image:
        width, height = image.size
        # A 3 x 2 equal grid, with square cells.
        if width < 3 or height < 2 or abs(width / height - 1.5) > .04:
            raise ValueError("Avatar artwork must use a 3-by-2 square grid.")
        box = (round(column * width / 3), round(row * height / 2),
               round((column + 1) * width / 3), round((row + 1) * height / 2))
        return image.crop(box).convert("RGB")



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


# <summary>
# Copper-rimmed panels, dark metal surfaces and teal status lights.
# Centralizing the palette makes future HUD changes easy.
# </summary>
COLORS = {
    "background": "#151313", "panel": "#24201d", "well": "#151a19",
    "field": "#302923", "rim": "#795437", "copper": "#a66d45",
    "gold": "#ebbd79", "text": "#eee3d3", "muted": "#b9ac9a",
    "teal": "#88e1cc", "teal_dark": "#24534a", "error": "#ff9c87",
    "disabled": "#a89a8c", "hover": "#4a3727",
}
UI_FONT = ("Segoe UI", 13)


def plate(parent, **kwargs):
    defaults = dict(fg_color=COLORS["panel"], border_width=1,
                    border_color=COLORS["rim"], corner_radius=7)
    return ctk.CTkFrame(parent, **(defaults | kwargs))


def label(parent, text, color=None, **kwargs):
    defaults = dict(text=text, text_color=color or COLORS["text"], font=UI_FONT, height=22)
    return ctk.CTkLabel(parent, **(defaults | kwargs))


def section(parent, text):
    # The horizontal rule separates actual groups of controls, not fake data.
    frame = ctk.CTkFrame(parent, fg_color="transparent")
    frame.grid_columnconfigure(1, weight=1)
    label(frame, text, color=COLORS["gold"], font=("Consolas", 12, "bold")).grid(row=0, column=0, sticky="w")
    ctk.CTkFrame(frame, height=1, fg_color=COLORS["rim"], corner_radius=0).grid(
        row=0, column=1, padx=(8, 0), sticky="ew")
    return frame


def button(parent, text, command, primary=False, **kwargs):
    defaults = dict(text=text, command=command, font=UI_FONT, height=31, width=104,
                    fg_color=COLORS["teal_dark"] if primary else COLORS["field"],
                    hover_color="#327567" if primary else COLORS["hover"],
                    text_color=COLORS["teal"] if primary else COLORS["gold"],
                    text_color_disabled=COLORS["disabled"],
                    border_width=1, border_color=COLORS["copper"], corner_radius=4)
    return ctk.CTkButton(parent, **(defaults | kwargs))


def menu(parent, values, **kwargs):
    defaults = dict(values=values, font=UI_FONT, dropdown_font=UI_FONT,
                    fg_color=COLORS["field"], button_color=COLORS["rim"],
                    button_hover_color=COLORS["copper"], text_color=COLORS["text"],
                    text_color_disabled=COLORS["disabled"], dropdown_fg_color=COLORS["panel"],
                    dropdown_hover_color=COLORS["hover"], dropdown_text_color=COLORS["text"],
                    corner_radius=4, height=31, dynamic_resizing=False)
    return ctk.CTkOptionMenu(parent, **(defaults | kwargs))


def entry(parent, value=None, placeholder=None, **kwargs):
    defaults = dict(font=UI_FONT, height=31, corner_radius=4,
                    fg_color=COLORS["well"], border_color=COLORS["rim"],
                    border_width=1, text_color=COLORS["text"],
                    placeholder_text_color=COLORS["muted"])
    if placeholder is not None:
        defaults["placeholder_text"] = placeholder
    widget = ctk.CTkEntry(parent, **(defaults | kwargs))
    if value is not None:
        widget.insert(0, value)
    return widget


class LocalAIAssistant(ctk.CTk):
    # <summary>
    # Set up the interface and a queue for safe worker-to-GUI communication.
    # </summary>
    def __init__(self):
        super().__init__()
        self.title("Dungeon Oracle | Maze AI Companion")
        self.game_bridge = GameBridge()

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
        self.avatar_photo = None
        self.avatar_cache = {}
        self.auto_speak = True
        self.speaking = False
        self.speech_process = None
        self.voice_probe = None
        self.speech_generation = 0
        self.speech_results = queue.Queue()
        self.available_voices = {}
        self.last_spoken_answer = ""

        # <summary>
        # Three-part console: engine controls, conversation terminal, and
        # instrument panel. All colors are centralized in the shared palette.
        # </summary>
        self.configure(fg_color=COLORS["background"])
        self.geometry("1380x850")
        self.minsize(1080, 760)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.last_elapsed = None
        self.last_tokens = None
        self.last_speed = None
        self.busy_since = None
        self._gear_phase = 0.0
        self._animation_last = time.monotonic()
        self._lamp_color = COLORS["gold"]
        self._last_animation_state = None

        # Brass header with an actual local-engine status lamp.
        header = plate(self, fg_color=COLORS["panel"])
        header.grid(row=0, column=0, padx=18, pady=(16, 10), sticky="ew")
        header.grid_columnconfigure(1, weight=1)
        header.grid_columnconfigure(3, weight=1)
        self.emblem = tk.Canvas(header, width=66, height=66, bg=COLORS["panel"],
                                highlightthickness=0)
        self.emblem.grid(row=0, column=0, rowspan=2, padx=(13, 6), pady=6)
        self.draw_emblem()
        label(header, "DUNGEON ORACLE", color=COLORS["gold"],
              font=("Georgia", 29, "bold")).grid(row=0, column=1, sticky="sw", pady=(8, 0))
        label(header, "LOCAL AI COMPANION  /  MAZE GAME",
              color=COLORS["muted"], font=("Consolas", 11)).grid(row=1, column=1, sticky="nw", pady=(0, 9))
        # The central mechanical eye is a live visual status indicator.
        self.oracle_eye = tk.Canvas(header, width=216, height=72, bg=COLORS["panel"],
                                    highlightthickness=0)
        self.oracle_eye.grid(row=0, column=2, rowspan=2, padx=(10, 10), pady=3)
        self.draw_oracle_eye(COLORS["gold"])
        status_panel = ctk.CTkFrame(header, fg_color="transparent")
        status_panel.grid(row=0, column=3, rowspan=2, padx=16, pady=8, sticky="e")
        self.engine_lamp = label(status_panel, "●  STANDBY", color=COLORS["gold"],
                                 font=("Consolas", 14, "bold"), anchor="e")
        self.engine_lamp.pack(anchor="e")
        self.status = label(status_panel, "No model loaded", color=COLORS["muted"],
                            anchor="e", wraplength=280, justify="right", font=("Segoe UI", 12))
        self.status.pack(anchor="e")
        # These controls expose the local game connection without replacing chat.
        links = ctk.CTkFrame(status_panel, fg_color="transparent")
        links.pack(anchor="e", pady=(4, 0))
        self.link_button = button(links, "Start Game Link", self.toggle_game_link, width=136)
        self.link_button.pack(side="left", padx=(0, 6))
        button(links, "How to use", self.show_game_help, width=96).pack(side="left")

        workspace = ctk.CTkFrame(self, fg_color="transparent")
        workspace.grid(row=1, column=0, padx=18, pady=(0, 16), sticky="nsew")
        workspace.grid_columnconfigure(1, weight=1)
        workspace.grid_rowconfigure(0, weight=1)

        # ENGINE CONTROLS: all model and generation settings are preserved.
        controls = plate(workspace, width=270)
        controls.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        controls.grid_columnconfigure(0, weight=1)
        controls.grid_columnconfigure(1, weight=1)
        section(controls, "ENGINE CONTROLS").grid(row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=(12, 10))
        label(controls, "Language model", anchor="w").grid(row=1, column=0, columnspan=2, padx=12, sticky="w")
        self.selector = menu(controls, list(self.models) or ["No models found"],
                             width=244, command=self.select_model)
        self.selector.grid(row=2, column=0, columnspan=2, padx=12, pady=(4, 8), sticky="ew")
        self.load_button = button(controls, "Load Model", self.load_model, primary=True)
        self.load_button.grid(row=3, column=0, columnspan=2, padx=12, pady=(0, 5), sticky="ew")
        self.switch_button = button(controls, "Switch Model", self.switch_model)
        self.switch_button.grid(row=4, column=0, padx=(12, 3), pady=3, sticky="ew")
        self.refresh_button = button(controls, "Refresh", self.refresh_models)
        self.refresh_button.grid(row=4, column=1, padx=(3, 12), pady=3, sticky="ew")
        section(controls, "INFERENCE SETTINGS").grid(row=5, column=0, columnspan=2, padx=12, pady=(14, 8), sticky="ew")

        def setting_title(text, row, col):
            label(controls, text, anchor="w").grid(
                row=row, column=col, padx=(12, 3) if col == 0 else (3, 12), sticky="w")

        def setting_widget(widget, row, col):
            widget.grid(row=row, column=col, padx=(12, 3) if col == 0 else (3, 12),
                        pady=(4, 8), sticky="ew")
            return widget

        setting_title("Processing", 6, 0)
        setting_title("Hybrid layers", 6, 1)
        self.mode_selector = setting_widget(menu(controls, ["GPU", "Hybrid", "CPU"], width=112,
                                             command=lambda _: self.set_busy(self.busy)), 7, 0)
        self.layers = setting_widget(entry(controls, "10", width=112), 7, 1)
        setting_title("Context", 8, 0)
        setting_title("Max tokens", 8, 1)
        self.context = setting_widget(menu(controls, ["2048", "4096", "8192"], width=112), 9, 0)
        self.context.set("4096")
        self.tokens = setting_widget(entry(controls, "512", width=112), 9, 1)
        setting_title("Temperature", 10, 0)
        self.temp = setting_widget(entry(controls, "0.7", width=112), 11, 0)
        section(controls, "PERSONALITY").grid(row=12, column=0, columnspan=2, padx=12, pady=(12, 8), sticky="ew")
        # Assignment 4.1 requires 3–5 personalities with only one active.
        # Exactly these five have matching portraits; the custom option
        # remains available in the earlier Assignment 5.1 application.
        self.persona_selector = menu(controls, list(AVATARS), width=244, command=self.change_personality)
        self.persona_selector.set(self.personality)
        self.persona_selector.grid(row=13, column=0, columnspan=2, padx=12, pady=4, sticky="ew")
        self.prompt_button = button(controls, "View System Prompt", self.show_prompt)
        self.prompt_button.grid(row=14, column=0, columnspan=2, padx=12, pady=5, sticky="ew")
        controls.grid_rowconfigure(15, weight=1)
        self.model_summary = label(controls, "", color=COLORS["muted"], wraplength=230,
                                   justify="left", anchor="w", font=("Consolas", 11))
        self.model_summary.grid(row=16, column=0, columnspan=2, padx=12, pady=12, sticky="sw")

        # CONSOLE: larger readable transcript with separate speaker colors.
        center = plate(workspace, fg_color=COLORS["panel"])
        center.grid(row=0, column=1, sticky="nsew", padx=(0, 10))
        center.grid_columnconfigure(0, weight=1)
        center.grid_rowconfigure(1, weight=1)
        console_header = ctk.CTkFrame(center, fg_color="transparent")
        console_header.grid(row=0, column=0, padx=12, pady=(10, 6), sticky="ew")
        # <summary>
        # The active portrait sits above the transcript. A single image
        # widget is updated each time a new personality is selected.
        # The brass frame matches the rest of our steampunk console.
        # </summary>
        console_header.grid_columnconfigure(1, weight=1)
        portrait_frame = plate(console_header, fg_color=COLORS["well"],
                               border_width=2, border_color=COLORS["copper"])
        portrait_frame.grid(row=0, column=0, rowspan=2, sticky="nw", padx=(0, 12))
        self.avatar_label = label(portrait_frame, "Avatar unavailable", color=COLORS["muted"],
                                  width=150, height=150, wraplength=140)
        self.avatar_label.pack(padx=4, pady=4)
        self.console_title = label(console_header, self.personality.upper(), color=COLORS["gold"],
                                   font=("Georgia", 20, "bold"), anchor="w", wraplength=250,
                                   justify="left")
        self.console_title.grid(row=0, column=1, sticky="sw", pady=(10, 0))
        self.avatar_description = label(console_header, "", color=COLORS["muted"],
                                        font=("Segoe UI", 12), anchor="w", wraplength=230, justify="left")
        self.avatar_description.grid(row=1, column=1, sticky="nw", pady=(4, 10))
        self.clear_chat_button = button(console_header, "Clear Chat", self.clear_chat, width=94)
        self.clear_chat_button.grid(row=0, column=2, sticky="ne", padx=(8, 0))
        self.update_avatar()
        self.chat = ctk.CTkTextbox(center, font=("Segoe UI", 15), wrap="word",
                                   fg_color=COLORS["well"], text_color=COLORS["text"],
                                   border_color=COLORS["rim"], border_width=1, corner_radius=4,
                                   scrollbar_button_color=COLORS["copper"], scrollbar_button_hover_color=COLORS["gold"])
        self.chat.grid(row=1, column=0, padx=12, pady=(4, 10), sticky="nsew")
        # Text tags keep responses easy to distinguish without changing content.
        self.chat.tag_config("user", foreground=COLORS["teal"])
        self.chat.tag_config("assistant", foreground=COLORS["gold"])
        self.chat.tag_config("system", foreground=COLORS["muted"])
        self.chat.tag_config("metrics", foreground=COLORS["teal"])
        self.chat.tag_config("error", foreground=COLORS["error"])
        self.chat.configure(state="disabled")
        # VOICE CONTROLS: narration is independent of the model inference state.
        speech_panel = plate(center, fg_color=COLORS["panel"])
        speech_panel.grid(row=2, column=0, padx=12, pady=(0, 8), sticky="ew")
        speech_panel.grid_columnconfigure(0, weight=1)
        speech_settings = ctk.CTkFrame(speech_panel, fg_color="transparent")
        speech_settings.grid(row=0, column=0, padx=8, pady=(5, 2), sticky="ew")
        label(speech_settings, "Voice", color=COLORS["gold"]).pack(side="left", padx=(0, 5))
        self.voice_selector = menu(speech_settings, ["Personality default"], width=172)
        self.voice_selector.pack(side="left", padx=(0, 8))
        label(speech_settings, "Rate", color=COLORS["gold"]).pack(side="left", padx=(0, 4))
        self.rate_selector = menu(speech_settings, ["Auto", "120", "145", "165", "185", "210"], width=76)
        self.rate_selector.pack(side="left")
        # Voice effects are independent of the base voice. Character FX
        # chooses the current role's profile and Clean bypasses processing.
        effects_row = ctk.CTkFrame(speech_panel, fg_color="transparent")
        effects_row.grid(row=1, column=0, padx=8, pady=2, sticky="ew")
        label(effects_row, "FX", color=COLORS["gold"]).pack(side="left", padx=(0, 5))
        self.effect_selector = menu(effects_row, ["Character FX", "Clean", *AVATARS], width=144)
        self.effect_selector.pack(side="left", padx=(0, 6))
        self.strength_selector = menu(effects_row, ["Medium", "Low", "High"], width=88)
        self.strength_selector.pack(side="left", padx=(0, 6))
        self.preview_voice_button = button(effects_row, "Preview", self.preview_voice, width=76)
        self.preview_voice_button.pack(side="left")
        speech_actions = ctk.CTkFrame(speech_panel, fg_color="transparent")
        speech_actions.grid(row=2, column=0, padx=8, pady=(2, 5), sticky="ew")
        self.auto_button = button(speech_actions, "Auto voice: ON", self.toggle_speech, primary=True, width=110)
        self.auto_button.pack(side="left", padx=(0, 5))
        self.replay_button = button(speech_actions, "Replay", self.replay_speech, width=74)
        self.replay_button.pack(side="left", padx=(0, 5))
        self.stop_voice_button = button(speech_actions, "Stop", self.stop_speech, width=65)
        self.stop_voice_button.pack(side="left", padx=(0, 5))
        self.voice_status = label(speech_actions, "Checking voices...", color=COLORS["muted"],
                                  font=("Consolas", 10), anchor="w", wraplength=160)
        self.voice_status.pack(side="left", fill="x", expand=True)
        self.update_voice_controls()

        composer = ctk.CTkFrame(center, fg_color="transparent")
        composer.grid(row=3, column=0, padx=12, pady=(0, 12), sticky="ew")
        composer.grid_columnconfigure(0, weight=1)
        self.message = entry(composer, placeholder="Enter a message or request a mission...", height=43)
        self.message.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.message.bind("<Return>", self.send_message)
        self.send_button = button(composer, "Send", self.send_message, primary=True, width=90, height=43)
        self.send_button.grid(row=0, column=1)

        # INSTRUMENTS: display measured values rather than decorative readings.
        panel = plate(workspace, width=252)
        panel.grid(row=0, column=2, sticky="ns")
        panel.grid_columnconfigure(0, weight=1)
        section(panel, "PERFORMANCE").grid(row=0, column=0, padx=12, pady=(12, 4), sticky="ew")
        self.speed_gauge = tk.Canvas(panel, width=224, height=114,
                                     bg=COLORS["panel"], highlightthickness=0)
        self.speed_gauge.grid(row=1, column=0, padx=12, pady=0)
        self.draw_gauge()
        metric_row = ctk.CTkFrame(panel, fg_color="transparent")
        metric_row.grid(row=2, column=0, padx=12, pady=(4, 4), sticky="ew")
        metric_row.grid_columnconfigure(0, weight=1)
        metric_row.grid_columnconfigure(1, weight=1)
        self.time_value = self.metric_tile(metric_row, 0, "LAST TIME", "—")
        self.token_value = self.metric_tile(metric_row, 1, "TOKENS", "—")
        self.activity = label(panel, "Waiting for a model", color=COLORS["muted"],
                              font=("Consolas", 11), wraplength=220)
        self.activity.grid(row=3, column=0, padx=10, pady=(1, 6), sticky="ew")
        section(panel, "IMAGE ATTACHMENT").grid(row=4, column=0, padx=12, pady=(12, 6), sticky="ew")
        image_well = ctk.CTkFrame(panel, fg_color=COLORS["well"], border_width=1,
                                  border_color=COLORS["rim"], corner_radius=4)
        image_well.grid(row=5, column=0, padx=12, pady=4, sticky="ew")
        self.image_label = label(image_well, "No image selected", width=224, height=128,
                                 color=COLORS["muted"], font=("Consolas", 11))
        self.image_label.pack(padx=2, pady=2)
        self.filename = label(panel, "", wraplength=220, color=COLORS["muted"], font=("Segoe UI", 11))
        self.filename.grid(row=6, column=0, padx=10, pady=(0, 2))
        self.upload_button = button(panel, "Upload Image", self.upload_image)
        self.upload_button.grid(row=7, column=0, padx=12, pady=3, sticky="ew")
        self.camera_button = button(panel, "Webcam Capture", self.capture_image)
        self.camera_button.grid(row=8, column=0, padx=12, pady=3, sticky="ew")
        self.clear_image_button = button(panel, "Clear Image", self.clear_image)
        self.clear_image_button.grid(row=9, column=0, padx=12, pady=3, sticky="ew")
        label(panel, "Images are sent only when you press Send.",
              wraplength=220, color=COLORS["muted"], font=("Segoe UI", 11)).grid(
                  row=10, column=0, padx=12, pady=(5, 10), sticky="ew")
        panel.grid_rowconfigure(11, weight=1)

        self.append_chat(f"Active personality: {self.personality}\nSelect a model and click Load Model.\n\n", "system")
        # Start our personality experiments with the small text model if present.
        small_model = "Dolphin3.0-Qwen2.5-3b_Q8_0_T.gguf"
        if small_model in self.models:
            self.selector.set(small_model)
        self.select_model(self.selector.get())
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.check_results)
        self.after(45, self.animate_clockwork)
        self.probe_voices()

    def toggle_game_link(self):
        # <summary>Open the port only when the user chooses to connect a game.</summary>
        if self.game_bridge.server is not None:
            if self.busy:
                self.append_chat("Wait for the current operation before stopping Game Link.\n", "system")
                return
            self.game_bridge.stop()
            self.link_button.configure(text="Start Game Link")
            self.append_chat("Game Link stopped.\n\n", "system")
            return
        try:
            self.game_bridge.start()
            self.link_button.configure(text="Stop Game Link")
            self.append_chat(f"Game Link listening at http://127.0.0.1:{PORT}\n"
                             "Waiting for a local game request.\n\n", "system")
        except OSError as error:
            self.append_chat(f"Game Link could not start: {error}\n", "error")

    def show_game_help(self):
        # <summary>In-app description and instructions for the final project.</summary>
        dialog = ctk.CTkToplevel(self)
        dialog.title("Dungeon Oracle | How to use")
        dialog.geometry("680x460")
        dialog.configure(fg_color=COLORS["panel"])
        dialog.transient(self)
        label(dialog, "DUNGEON ORACLE", color=COLORS["gold"],
              font=("Georgia", 24, "bold")).pack(pady=(18, 8))
        box = ctk.CTkTextbox(dialog, wrap="word", fg_color=COLORS["well"],
                             text_color=COLORS["text"], font=("Segoe UI", 15))
        box.pack(fill="both", expand=True, padx=18, pady=8)
        box.insert("1.0",
            "Dungeon Oracle is a local AI companion for an Unreal Engine maze game. "
            "It turns game-state information into contextual hints and missions.\n\n"
            "1. Select a model (Dolphin Qwen 3B recommended) and click Load Model.\n"
            "2. Click Start Game Link to open the localhost connection.\n"
            "3. In the connected maze game, request a mission or hint. The response "
            "appears in this console and is returned to the game.\n"
            "4. Turn Auto voice on to hear the Oracle narrate its response.\n"
            "5. Stop Game Link when finished. You can still use regular chat, "
            "personalities and vision when a compatible model is loaded.\n\n"
            "Game Link: http://127.0.0.1:8765/quest (POST JSON)\n"
            "The Oracle suggests objectives; it does not change gameplay or grant rewards. "
            "It knows only the game information sent to it.")
        box.configure(state="disabled")
        button(dialog, "Close", dialog.destroy, primary=True).pack(pady=(4, 14))

    def poll_game_link(self):
        # <summary>Only Tk's main thread reads or updates the GUI and model settings.</summary>
        try:
            state, future = self.game_bridge.jobs.get_nowait()
        except queue.Empty:
            return
        if future.cancelled():
            return
        if self.busy or not self.model_id:
            finish_job(future, 503, {"error": "Load a model and wait until the Oracle is ready."})
            return
        self.stop_speech()
        self.last_spoken_answer = ""
        self.append_chat("MAZE GAME  /  " + state["request"].upper() + "\n", "user")
        self.append_chat(json.dumps(state, ensure_ascii=False) + "\n\n")
        self.set_busy(True)
        self.status.configure(text="Dungeon Oracle is generating game guidance...")
        threading.Thread(target=self.game_quest_worker,
                         args=(self.url, self.model_id, state, future), daemon=True).start()

    def game_quest_worker(self, url, model_id, state, future):
        # <summary>Use the loaded local model without mixing game prompts with ordinary chat.</summary>
        start = time.perf_counter()
        try:
            response = local_request("POST", url + "/v1/chat/completions", json={
                "model": model_id, "messages": quest_messages(state), "max_tokens": 160,
                "temperature": 0.5, "stream": False}, timeout=(5, 75))
            response.raise_for_status()
            data = response.json()
            answer = (data["choices"][0]["message"].get("content") or "").strip()
            if not answer:
                raise ValueError("The model returned no visible response.")
            elapsed = time.perf_counter() - start
            count = (data.get("usage") or {}).get("completion_tokens")
            finish_job(future, 200, {"answer": answer, "level": state["level"],
                                    "request": state["request"], "seconds": round(elapsed, 2)})
            self.results.put(("game_answer", (answer, elapsed, count)))
        except Exception as error:
            finish_job(future, 502, {"error": "Local model could not generate guidance."})
            self.results.put(("error", f"Game Link: {error}"))

    # <summary>
    # A small child process owns the speech engine, so SAPI5 never blocks
    # the Tk event loop or shares COM objects between threads. The child reads
    # JSON through stdin; no chat text is passed in command-line arguments.
    # </summary>
    def launch_speech_process(self, request, kind, generation):
        process = subprocess.Popen(
            [sys.executable, str(SPEECH_WORKER)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        def wait_for_worker():
            try:
                # The parent owns the temporary WAV files and removes them even
                # when the child is cancelled. Clean speech needs no file.
                with tempfile.TemporaryDirectory(prefix="oracle_voice_") as directory:
                    payload = dict(request, working_dir=directory)
                    try:
                        stdout, stderr = process.communicate(json.dumps(payload, ensure_ascii=True),
                                                            timeout=600 if kind == "speech" else 20)
                    except Exception:
                        if process.poll() is None:
                            process.kill()
                            process.communicate()
                        raise
                if process.returncode != 0:
                    raise RuntimeError(stderr.strip() or f"Speech process exited: {process.returncode}")
                value = None
                if kind == "voices":
                    result = next((line for line in stdout.splitlines() if line.startswith("TTS_RESULT:")), None)
                    if not result:
                        raise RuntimeError("No voice list returned.")
                    value = json.loads(result[len("TTS_RESULT:"):])
                self.speech_results.put((kind, generation, value, None))
            except Exception as error:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                self.speech_results.put((kind, generation, None, str(error)))
        threading.Thread(target=wait_for_worker, daemon=True).start()
        return process

    def probe_voices(self):
        try:
            self.voice_probe = self.launch_speech_process({"action": "voices"}, "voices", 0)
        except Exception as error:
            self.voice_status.configure(text="Voice check failed", text_color=COLORS["error"])
            self.append_chat(f"Speech check: {error}\n\n", "error")

    def update_voice_controls(self):
        self.replay_button.configure(state="normal" if self.last_spoken_answer and not self.speaking and not self.busy else "disabled")
        self.stop_voice_button.configure(state="normal" if self.speaking else "disabled")
        self.preview_voice_button.configure(state="normal" if not self.speaking and not self.busy else "disabled")
        self.auto_button.configure(text="Auto voice: ON" if self.auto_speak else "Auto voice: OFF")

    def toggle_speech(self):
        self.auto_speak = not self.auto_speak
        if not self.auto_speak:
            self.stop_speech()
        self.update_voice_controls()

    def voice_settings(self):
        # Each character gets a distinctive default pace, with optional voice
        # preferences when those voices exist on this Windows installation.
        rate, preferred = VOICE_PROFILES[self.personality]
        selected = self.voice_selector.get()
        voice = self.available_voices.get(selected)
        if selected == "Personality default":
            for keyword in preferred:
                voice = next((vid for name, vid in self.available_voices.items()
                              if keyword.lower() in name.lower()), None)
                if voice:
                    break
        override = self.rate_selector.get()
        return voice, int(override) if override != "Auto" else rate

    @staticmethod
    def readable_speech(text):
        # Remove Markdown formatting markers and code fences, while retaining
        # the response's words. Do not narrate benchmark numbers or system text.
        text = re.sub(r"```[\s\S]*?```", " Code example omitted from narration. ", text)
        text = re.sub(r"!?\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"(?m)^\s*#+\s*", "", text)
        text = text.replace("*", "").replace("`", "").replace("_", " ")
        return text.strip()

    def preview_voice(self):
        # Preview speech without loading a model or altering conversation history.
        samples = {
            "Dungeon Oracle": "Welcome, loyal Minion. The ancient machinery whispers. A secret mission awaits you beneath the dungeon.",
            "Sarcastic Minion": "Another trap? Brilliant. I was getting bored of the ones that actually worked.",
            "Game Developer": "Let's build a better dungeon. We can start with a simple prototype and test it together.",
            "Professor": "An interesting question. Let us begin with a clear example and work through the concept.",
            "Friendly Assistant": "Hello! I'm ready to help. What would you like to work on today?",
        }
        if not self.busy and not self.speaking:
            self.speak_answer(samples[self.personality])

    def speak_answer(self, answer):
        text = self.readable_speech(answer)
        if not text or self.closing.is_set():
            return
        self.stop_speech()
        voice, rate = self.voice_settings()
        effect = self.effect_selector.get()
        if effect == "Character FX":
            effect = self.personality
        strength = self.strength_selector.get()
        self.speech_generation += 1
        try:
            self.speech_process = self.launch_speech_process(
                {"action": "speak", "text": text, "voice": voice, "rate": rate,
                 "effect": effect, "strength": strength},
                "speech", self.speech_generation)
            self.speaking = True
            self.voice_status.configure(text=f"Narrating · {effect}", text_color=COLORS["teal"])
        except Exception as error:
            self.speech_process = None
            self.speaking = False
            self.voice_status.configure(text="Speech failed", text_color=COLORS["error"])
            self.append_chat(f"Speech error: {error}\n\n", "error")
        self.update_voice_controls()
        self.update_hud()

    def replay_speech(self):
        if self.last_spoken_answer and not self.busy:
            self.speak_answer(self.last_spoken_answer)

    def stop_speech(self):
        # Invalidate the old request so its delayed result cannot stop or
        # reset a newer narration. The waiter thread reaps the child process.
        self.speech_generation += 1
        process = self.speech_process
        was_speaking = self.speaking
        self.speech_process = None
        self.speaking = False
        if process is not None and process.poll() is None:
            # Windows termination stops the SAPI5 audio owned by the child.
            try:
                process.terminate()
            except OSError:
                pass
        if was_speaking:
            self.voice_status.configure(text="Narration stopped", text_color=COLORS["muted"])
        self.update_voice_controls()

    def poll_speech_results(self):
        # Separate from LLM results: reaching the end of speech must not unlock
        # or reset controls while the chat model is still generating.
        try:
            while True:
                kind, generation, value, error = self.speech_results.get_nowait()
                if kind == "voices":
                    self.voice_probe = None
                    if error:
                        self.voice_status.configure(text="Voice check failed", text_color=COLORS["error"])
                        self.append_chat(f"Speech check: {error}\n\n", "error")
                    else:
                        names = {}
                        for voice in value:
                            name = voice["name"]
                            unique = name
                            suffix = 2
                            while unique in names:
                                unique = f"{name} ({suffix})"
                                suffix += 1
                            names[unique] = voice["id"]
                        self.available_voices = names
                        self.voice_selector.configure(values=["Personality default", *names])
                        if not self.speaking:
                            self.voice_status.configure(text=f"{len(names)} local voice(s) ready", text_color=COLORS["muted"])
                elif generation == self.speech_generation:
                    self.speaking = False
                    self.speech_process = None
                    self.voice_status.configure(text="Speech failed" if error else "Narration complete",
                                                text_color=COLORS["error"] if error else COLORS["muted"])
                    if error:
                        self.append_chat(f"Speech error: {error}\n\n", "error")
                self.update_voice_controls()
        except queue.Empty:
            pass

    # <summary>
    # Draw an actual toothed clockwork gear from polar coordinates.
    # The phase changes the tooth and spoke positions without changing the
    # center of the gear. All artwork is generated by Tkinter.
    # </summary>
    def draw_gear(self, canvas, cx, cy, radius, teeth, phase):
        points = []
        for tooth in range(teeth):
            for offset, scale in ((0.0, .82), (.19, 1.0), (.51, 1.0), (.72, .82)):
                angle = phase + (tooth + offset) * math.tau / teeth
                points.extend((cx + radius * scale * math.cos(angle),
                               cy + radius * scale * math.sin(angle)))
        canvas.create_polygon(*points, fill=COLORS["rim"], outline=COLORS["gold"], width=1)
        inner = radius * .68
        canvas.create_oval(cx-inner, cy-inner, cx+inner, cy+inner,
                           fill=COLORS["well"], outline=COLORS["copper"], width=2)
        for spoke in range(5):
            angle = phase + spoke * math.tau / 5
            canvas.create_line(cx, cy, cx+inner*math.cos(angle), cy+inner*math.sin(angle),
                               fill=COLORS["copper"], width=max(2, int(radius / 9)))
        hub = radius * .26
        canvas.create_oval(cx-hub, cy-hub, cx+hub, cy+hub,
                           fill=COLORS["field"], outline=COLORS["gold"], width=1)

    @staticmethod
    def mix_color(first, second, amount):
        # Blend RGB values for a gentle optical glow, not a flashing strobe.
        amount = max(0.0, min(1.0, amount))
        left = [int(first[i:i+2], 16) for i in (1, 3, 5)]
        right = [int(second[i:i+2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{round(a + (b-a)*amount):02x}" for a, b in zip(left, right))

    def draw_emblem(self, color=None, phase=0.0):
        canvas = self.emblem
        canvas.delete("all")
        self.draw_gear(canvas, 33, 33, 30, 12, phase)
        canvas.create_oval(16, 16, 50, 50, fill=COLORS["well"],
                           outline=COLORS["gold"], width=2)
        glow = color or COLORS["gold"]
        canvas.create_oval(22, 22, 44, 44, fill=glow, outline=COLORS["copper"], width=2)
        canvas.create_oval(28, 28, 38, 38, fill=COLORS["well"], outline="")
        canvas.create_oval(29, 29, 33, 33, fill=COLORS["text"], outline="")

    # <summary>
    # The mechanical eye is an original vector drawing made with canvas shapes.
    # When a real operation is running, its iris rotates and the side gears
    # counter-rotate. The eye has no camera or sensor connection of its own.
    # </summary>
    def draw_oracle_eye(self, color, phase=0.0, working=False):
        c = self.oracle_eye
        c.delete("all")
        cx, cy = 108, 36
        # Copper pipes, side gears and the central bolted metal housing.
        for y in (20, 52):
            c.create_line(6, y, 210, y, fill=COLORS["rim"], width=4)
            c.create_line(6, y-1, 210, y-1, fill=COLORS["copper"], width=1)
        self.draw_gear(c, 30, cy, 25, 12, phase)
        self.draw_gear(c, 186, cy, 25, 12, -phase + math.pi/12)
        c.create_polygon(43, 36, 63, 13, 91, 5, 125, 5, 153, 13,
                         173, 36, 153, 59, 125, 67, 91, 67, 63, 59,
                         fill=COLORS["field"], outline=COLORS["copper"], width=2)
        c.create_line(46, 35, 65, 15, 92, 8, 124, 8, 151, 15, 170, 35,
                      fill=COLORS["gold"], width=1)
        # Rivets are part of the eye's casing, not decorative status readouts.
        for x, y in ((58, 35), (158, 35), (80, 16), (136, 16),
                     (80, 56), (136, 56)):
            c.create_oval(x-3, y-3, x+3, y+3, fill=COLORS["copper"],
                          outline=COLORS["gold"], width=1)
            c.create_line(x-1, y+1, x+1, y-1, fill=COLORS["background"], width=1)
        # A dark optical chamber with concentric brass rings and aperture blades.
        c.create_oval(75, 3, 141, 69, fill=COLORS["well"], outline=COLORS["rim"], width=3)
        c.create_oval(80, 8, 136, 64, fill=COLORS["well"], outline=COLORS["gold"], width=1)
        optical = COLORS["teal"] if working else color
        pulse = .72 + .28 * (1 + math.sin(phase * 1.8)) / 2 if working else .76
        glow = self.mix_color(COLORS["teal_dark"] if working or color == COLORS["teal"]
                              else COLORS["rim"], optical, pulse)
        c.create_oval(cx-23, cy-23, cx+23, cy+23, fill=COLORS["well"], outline=glow, width=3)
        for i in range(12):
            a = phase * -.7 + i * math.tau / 12
            b = a + .25
            c.create_polygon(cx+8*math.cos(a), cy+8*math.sin(a),
                             cx+19*math.cos(b), cy+19*math.sin(b),
                             cx+19*math.cos(b+.39), cy+19*math.sin(b+.39),
                             cx+10*math.cos(a+.5), cy+10*math.sin(a+.5),
                             fill=self.mix_color(COLORS["field"], glow, .58 + .22*(i%2)),
                             outline=COLORS["well"])
        c.create_oval(cx-11, cy-11, cx+11, cy+11, fill=glow, outline=optical, width=1)
        pupil = 5.8 + 1.8 * math.sin(phase * 1.2) if working else 6.5
        c.create_oval(cx-pupil, cy-pupil, cx+pupil, cy+pupil,
                      fill=COLORS["background"], outline="")
        c.create_oval(cx-5, cy-7, cx-2, cy-4, fill=COLORS["text"], outline="")

    # <summary>
    # Tkinter animation runs on its own event-loop timer. No sleeping, worker
    # threads, or extra GPU work are used to draw it. When the model is idle
    # the phase is frozen and no frames are redrawn until the state changes.
    # </summary>
    def animate_clockwork(self):
        if self.closing.is_set():
            return
        now = time.monotonic()
        delta = min(.15, max(0.0, now - self._animation_last))
        self._animation_last = now
        if self.busy or self.speaking:
            self._gear_phase += delta * 2.25
            self.draw_emblem(self._lamp_color, self._gear_phase)
            self.draw_oracle_eye(self._lamp_color, self._gear_phase, working=True)
        self.after(45, self.animate_clockwork)

    # <summary>
    # The speedometer uses real completion tokens divided by request time.
    # The scale expands for faster hardware; idle reads as unavailable.
    # </summary>
    def draw_gauge(self):
        c = self.speed_gauge
        c.delete("all")
        speed = self.last_speed
        maximum = max(100, math.ceil((speed or 0) / 50) * 50)
        cx, cy, radius = 112, 91, 75
        c.create_arc(cx-radius, cy-radius, cx+radius, cy+radius, start=0,
                     extent=180, style="arc", width=8, outline=COLORS["rim"])
        for index in range(11):
            angle = math.pi - index * math.pi / 10
            c.create_line(cx+radius*math.cos(angle), cy-radius*math.sin(angle),
                          cx+(radius-11)*math.cos(angle), cy-(radius-11)*math.sin(angle),
                          fill=COLORS["gold"], width=2)
        if speed is not None:
            fraction = min(1, max(0, speed / maximum))
            if fraction:
                c.create_arc(cx-radius, cy-radius, cx+radius, cy+radius,
                             start=180-fraction*180, extent=fraction*180,
                             style="arc", width=5, outline=COLORS["teal"])
            angle = math.pi - fraction * math.pi
            # A short pointer at the rim keeps the numeric readout unobstructed.
            c.create_line(cx+55*math.cos(angle), cy-55*math.sin(angle),
                          cx+72*math.cos(angle), cy-72*math.sin(angle),
                          fill=COLORS["teal"], width=3)
        c.create_oval(cx-4, cy-4, cx+4, cy+4, fill=COLORS["copper"], outline=COLORS["gold"])
        c.create_text(cx, 58, text=f"{speed:.2f}" if speed is not None else "—",
                      fill=COLORS["teal"], font=("Consolas", 19, "bold"))
        c.create_text(cx, 77, text="tokens/sec", fill=COLORS["muted"], font=("Consolas", 9))
        c.create_text(33, 106, text="0", fill=COLORS["muted"], font=("Consolas", 9))
        c.create_text(191, 106, text=str(maximum), fill=COLORS["muted"], font=("Consolas", 9))

    def metric_tile(self, parent, column, title, initial):
        tile = plate(parent, fg_color=COLORS["well"])
        tile.grid(row=0, column=column, sticky="ew", padx=(0, 3) if column == 0 else (3, 0))
        label(tile, title, color=COLORS["muted"], font=("Consolas", 10)).pack(pady=(5, 0))
        value = label(tile, initial, color=COLORS["teal"], font=("Consolas", 16, "bold"))
        value.pack(pady=(0, 5))
        return value

    # <summary>
    # Update indicators from actual application state. The timer is elapsed
    # worker time, not an invented percentage or hardware utilization reading.
    # </summary>
    def update_hud(self):
        status = self.status.cget("text")
        if self.busy:
            name, color = "WORKING", COLORS["gold"]
            elapsed = time.monotonic() - self.busy_since if self.busy_since is not None else 0
            activity = f"Operation elapsed: {elapsed:.1f}s"
        elif "error" in status.lower() or "backend stopped" in status.lower() or "invalid settings" in status.lower():
            name, color, activity = "CHECK CONSOLE", COLORS["error"], "See conversation or log"
        elif self.speaking:
            name, color, activity = "SPEAKING", COLORS["teal"], "Response narration"
        elif self.model_id:
            name, color, activity = "ONLINE", COLORS["teal"], "Ready for input"
        else:
            name, color, activity = "STANDBY", COLORS["gold"], "Waiting for a model"
        self.engine_lamp.configure(text=f"●  {name}", text_color=color)
        self.activity.configure(text=activity)
        animation_state = (color, self.busy or self.speaking)
        if self._last_animation_state != animation_state:
            self._lamp_color = color
            self._last_animation_state = animation_state
            self.draw_emblem(color, self._gear_phase)
            self.draw_oracle_eye(color, self._gear_phase, working=self.busy or self.speaking)
        mode = self.mode or self.mode_selector.get()
        capability = ("Text + Vision" if self.vision else "Text only") if self.model_id else "Not loaded"
        # The full filename is visible here even if the dropdown clips long names.
        summary = f"{self.selector.get()}\n\n{mode} requested  |  {capability}\nLocal server: 127.0.0.1"
        if self.model_summary.cget("text") != summary:
            self.model_summary.configure(text=summary)

    def update_metrics(self, elapsed=None, count=None):
        self.last_elapsed, self.last_tokens = elapsed, count
        self.last_speed = count / max(elapsed, 0.000001) if elapsed is not None and count is not None else None
        self.time_value.configure(text=f"{elapsed:.2f}s" if elapsed is not None else "—")
        self.token_value.configure(text=str(count) if count is not None else "—")
        self.draw_gauge()


    # <summary>Update chat widgets only from the main GUI thread.</summary>
    def append_chat(self, text, tag=None):
        self.chat.configure(state="normal")
        if tag:
            self.chat.insert("end", text, (tag,))
        else:
            self.chat.insert("end", text)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    # <summary>
    # Lock model settings during inference and while a model is loaded.
    # Generation settings can be changed between messages.
    # </summary>
    def set_busy(self, busy):
        if busy and not self.busy:
            self.busy_since = time.monotonic()
        elif not busy:
            self.busy_since = None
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
        self.update_voice_controls()
        self.update_hud()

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
        self.stop_speech()
        self.last_spoken_answer = ""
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
        self.stop_speech()
        self.last_spoken_answer = ""
        self.model_id = self.url = self.mode = None
        self.vision = False
        self.messages = [self.active_system_message()]
        self.update_metrics()
        self.clear_image()

    # <summary>
    # Close the server even if loading or generating. The event prevents
    # a startup worker from launching a process after the window closes.
    # </summary>
    def on_close(self):
        self.closing.set()
        self.game_bridge.stop()
        self.stop_speech()
        if self.voice_probe is not None and self.voice_probe.poll() is None:
            try:
                self.voice_probe.terminate()
            except OSError:
                pass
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
        small.thumbnail((216, 120), Image.Resampling.LANCZOS)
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
    # Keep the displayed character tied to the same personality used
    # by the system prompt. Cache CTkImage objects for instant switching.
    # If the artwork is missing the chat app still works normally.
    # </summary>
    def update_avatar(self):
        name = self.personality
        self.console_title.configure(text=name.upper())
        self.avatar_description.configure(text=AVATARS[name][2])
        try:
            if name not in self.avatar_cache:
                portrait = avatar_tile(name)
                self.avatar_cache[name] = ctk.CTkImage(
                    light_image=portrait, dark_image=portrait, size=(150, 150))
            self.avatar_photo = self.avatar_cache[name]
            self.avatar_label.configure(image=self.avatar_photo, text="")
        except (OSError, ValueError) as error:
            self.avatar_photo = None
            self.avatar_label.configure(image=None, text="Avatar unavailable")
            self.avatar_description.configure(text="Place avatar_atlas.png beside this script.")
            print(f"Avatar error: {error}")

    # <summary>
    # A new personality must start with clean history. Otherwise the model
    # could imitate the previous character's responses instead of the new role.
    # Changing the role does not require reloading model weights.
    # </summary>
    def change_personality(self, name):
        if self.busy:
            self.persona_selector.set(self.personality)
            return
        if name in AVATARS and name != self.personality:
            self.personality = name
            self.update_avatar()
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
        dialog.configure(fg_color=COLORS["panel"])
        dialog.geometry("660x420")
        dialog.transient(self)
        dialog.grid_columnconfigure(0, weight=1)
        dialog.grid_rowconfigure(1, weight=1)
        is_custom = self.personality == CUSTOM_PERSONALITY
        label(dialog, self.personality, color=COLORS["gold"],
              font=("Georgia", 20, "bold")).grid(row=0, column=0, pady=12)
        editor = ctk.CTkTextbox(dialog, wrap="word", fg_color=COLORS["well"],
                                text_color=COLORS["text"], border_width=1, border_color=COLORS["rim"],
                                font=("Segoe UI", 14))
        editor.grid(row=1, column=0, sticky="nsew", padx=16, pady=8)
        editor.insert("1.0", self.active_system_message()["content"])
        if not is_custom:
            editor.configure(state="disabled")
        feedback = label(dialog, (
            "Applying a new prompt clears the conversation." if is_custom
            else "This system prompt defines the active character."))
        feedback.grid(row=2, column=0, pady=6)

        def apply_prompt():
            prompt = editor.get("1.0", "end-1c").strip()
            if not prompt:
                feedback.configure(text="Please enter a personality prompt.")
                return
            self.custom_prompt = prompt
            dialog.destroy()
            self.clear_chat()

        button(dialog, "Apply Prompt" if is_custom else "Close",
               apply_prompt if is_custom else dialog.destroy, primary=True).grid(
                          row=3, column=0, pady=(5, 15))
        dialog.wait_visibility()
        dialog.grab_set()

    def clear_chat(self):
        if self.busy:
            return
        self.stop_speech()
        self.last_spoken_answer = ""
        self.update_voice_controls()
        self.messages = [self.active_system_message()]
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self.clear_image()
        self.append_chat(f"Started a new conversation as {self.personality}.\n\n", "system")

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
        self.stop_speech()
        self.last_spoken_answer = ""
        text = text or "Describe this image."
        content = text
        if self.image is not None and self.vision:
            buffer = io.BytesIO()
            self.image.save(buffer, format="JPEG", quality=90)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            content = [{"type": "text", "text": text},
                       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}]
            self.append_chat(f"Attached image: {self.image_name}\n", "system")
        self.append_chat("You\n", "user")
        self.append_chat(f"{text}\n\n")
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
                    self.update_metrics()
                    self.clear_image()
                    self.status.configure(text=f"Ready | {self.mode} requested | " + ("Vision + Text" if self.vision else "Text only"))
                    self.append_chat(f"Loaded: {name} ({self.mode} requested)\nActive personality: {self.personality}\n\n", "system")
                elif kind == "unloaded":
                    self.reset_model()
                    self.status.configure(text="No model loaded")
                    self.append_chat("Model unloaded. Select another model and click Load Model.\n\n", "system")
                elif kind == "camera":
                    self.set_image(value, "Webcam capture")
                    self.status.configure(text="Webcam image ready")
                elif kind == "game_answer":
                    answer, elapsed, count = value
                    self.append_chat("DUNGEON ORACLE  /  GAME RESPONSE\n", "assistant")
                    self.append_chat(answer + "\n\n")
                    self.update_metrics(elapsed, count)
                    self.status.configure(text=f"Game response | {elapsed:.2f}s")
                    self.last_spoken_answer = answer
                    if self.auto_speak:
                        self.speak_answer(answer)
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
                    self.append_chat(f"{self.personality}  /  {display_name}\n", "assistant")
                    self.append_chat(f"{answer or '[No response generated]'}\n\n")
                    self.update_metrics(elapsed, count)
                    self.append_chat(f"PERFORMANCE RESULTS\nResponse time: {elapsed:.2f} seconds\n", "metrics")
                    if count is not None:
                        self.append_chat(f"Output tokens: {count}\nAverage output speed: {count / max(elapsed, 0.000001):.2f} tokens/sec\n", "metrics")
                    self.append_chat("\n")
                    self.status.configure(text=f"Ready | {self.mode} requested | Last: {elapsed:.2f}s")
                    self.last_spoken_answer = answer.strip()
                    if self.auto_speak and self.last_spoken_answer:
                        self.speak_answer(self.last_spoken_answer)
                else:
                    self.append_chat(f"Error: {value}\n\n", "error")
                    self.status.configure(text="Error - check chat")
                self.set_busy(False)
        except queue.Empty:
            pass
        # Recover the controls if the backend unexpectedly crashes.
        if not self.busy and self.model_id and (self.process is None or self.process.poll() is not None):
            self.reset_model()
            self.status.configure(text="Backend stopped. See llama_server.log.")
            self.set_busy(False)
        self.poll_game_link()
        self.poll_speech_results()
        self.update_hud()
        self.after(100, self.check_results)


if __name__ == "__main__":
    app = LocalAIAssistant()
    app.mainloop()
