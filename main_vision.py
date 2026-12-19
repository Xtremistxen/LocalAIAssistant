import base64
import io
import queue
import threading
import time
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
import cv2
import requests
from PIL import Image, ImageOps

# <summary>
# Set up the appearance and local server address.
# All AI requests go to our own computer, not a cloud API.
# </summary>
ctk.set_appearance_mode('dark')
ctk.set_default_color_theme('blue')
SERVER = 'http://127.0.0.1:8080'
SYSTEM_MESSAGE = {'role': 'system', 'content': 'You are a friendly, helpful AI assistant.'}


class LocalAIAssistant(ctk.CTk):
    # <summary>
    # Create our main window, controls, and conversation storage.
    # </summary>
    def __init__(self):
        super().__init__()
        self.title('Local AI Assistant | Vision')
        self.geometry('1100x740')
        self.minsize(850, 550)
        self.messages = [SYSTEM_MESSAGE.copy()]
        self.results = queue.Queue()
        self.busy = False
        self.model_id = None
        self.vision = False
        self.image = None
        self.image_name = ''
        self.preview = None
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(self, text='Local AI Assistant | Vision', font=('Arial', 26, 'bold')).grid(row=0, column=0, pady=15)
        toolbar = ctk.CTkFrame(self)
        toolbar.grid(row=1, column=0, padx=20, sticky='ew')
        self.connect_button = ctk.CTkButton(toolbar, text='Connect / Refresh', command=self.connect)
        self.connect_button.pack(side='left', padx=10, pady=10)
        self.clear_chat_button = ctk.CTkButton(toolbar, text='Clear Chat', command=self.clear_chat)
        self.clear_chat_button.pack(side='left', padx=5)
        self.status = ctk.CTkLabel(toolbar, text='Not connected', wraplength=550)
        self.status.pack(side='left', padx=10)

        # Put the chat and image preview next to each other.
        body = ctk.CTkFrame(self, fg_color='transparent')
        body.grid(row=2, column=0, padx=20, pady=10, sticky='nsew')
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)
        self.chat_box = ctk.CTkTextbox(body, font=('Arial', 15), wrap='word')
        self.chat_box.grid(row=0, column=0, sticky='nsew', padx=(0, 10))
        self.chat_box.configure(state='disabled')
        panel = ctk.CTkFrame(body, width=260)
        panel.grid(row=0, column=1, sticky='ns')
        ctk.CTkLabel(panel, text='Image Attachment', font=('Arial', 18, 'bold')).pack(pady=12)
        self.image_label = ctk.CTkLabel(panel, text='No image selected', width=240, height=200)
        self.image_label.pack(padx=10, pady=8)
        self.filename = ctk.CTkLabel(panel, text='', wraplength=230)
        self.filename.pack(padx=10)
        self.upload_button = ctk.CTkButton(panel, text='Upload Image', command=self.upload_image)
        self.upload_button.pack(padx=12, pady=8, fill='x')
        self.camera_button = ctk.CTkButton(panel, text='Webcam Capture', command=self.capture_image)
        self.camera_button.pack(padx=12, pady=8, fill='x')
        self.clear_image_button = ctk.CTkButton(panel, text='Clear Image', command=self.clear_image)
        self.clear_image_button.pack(padx=12, pady=8, fill='x')

        input_frame = ctk.CTkFrame(self)
        input_frame.grid(row=3, column=0, padx=20, pady=(0, 20), sticky='ew')
        input_frame.grid_columnconfigure(0, weight=1)
        self.message_entry = ctk.CTkEntry(input_frame, placeholder_text='Ask your AI something...', height=45)
        self.message_entry.grid(row=0, column=0, padx=10, pady=10, sticky='ew')
        self.message_entry.bind('<Return>', self.send_message)
        self.send_button = ctk.CTkButton(input_frame, text='Send', width=100, height=45, command=self.send_message)
        self.send_button.grid(row=0, column=1, padx=10, pady=10)
        self.append_chat('Welcome! Connect to your local llama.cpp server to begin.\n\n')
        self.set_busy(False)
        self.after(100, self.check_results)
        self.after(200, self.connect)

    # <summary>
    # Only the GUI thread updates widgets. Workers return data through a queue.
    # </summary>
    def append_chat(self, text):
        self.chat_box.configure(state='normal')
        self.chat_box.insert('end', text)
        self.chat_box.configure(state='disabled')
        self.chat_box.see('end')

    def set_busy(self, busy):
        self.busy = busy
        idle = 'disabled' if busy else 'normal'
        self.connect_button.configure(state=idle)
        self.clear_chat_button.configure(state=idle)
        self.message_entry.configure(state=idle)
        self.send_button.configure(state='normal' if not busy and self.model_id else 'disabled')
        image_state = 'normal' if not busy and self.vision else 'disabled'
        self.upload_button.configure(state=image_state)
        self.camera_button.configure(state=image_state)
        self.clear_image_button.configure(state='normal' if not busy and self.image is not None else 'disabled')

    # <summary>
    # Ask the server which model is loaded and whether it supports images.
    # </summary>
    def connect(self):
        if self.busy:
            return
        self.set_busy(True)
        self.status.configure(text='Connecting...')
        threading.Thread(target=self.connect_worker, daemon=True).start()

    def connect_worker(self):
        try:
            response = requests.get(SERVER + '/v1/models', timeout=10)
            response.raise_for_status()
            data = response.json()
            model = data['data'][0]
            modalities = model.get('architecture', {}).get('input_modalities', [])
            capabilities = next((m.get('capabilities', []) for m in data.get('models', []) if m.get('model') == model['id']), [])
            self.results.put(('connected', (model['id'], 'image' in modalities or 'multimodal' in capabilities)))
        except Exception as error:
            self.results.put(('connection_error', str(error)))

    # <summary>
    # Open a local image, fix its orientation, and show a small preview.
    # </summary>
    def upload_image(self):
        path = filedialog.askopenfilename(filetypes=[('Images', '*.png *.jpg *.jpeg *.webp *.bmp'), ('All files', '*.*')])
        if not path:
            return
        try:
            with Image.open(path) as source:
                self.set_image(ImageOps.exif_transpose(source).convert('RGB'), Path(path).name)
        except Exception as error:
            self.append_chat(f'Image error: {error}\n\n')

    def set_image(self, image, name):
        # Resize large images to reduce memory and vision processing costs.
        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        self.image = image.copy()
        self.image_name = name
        small = image.copy()
        small.thumbnail((240, 200), Image.Resampling.LANCZOS)
        self.preview = ctk.CTkImage(light_image=small, dark_image=small, size=small.size)
        self.image_label.configure(image=self.preview, text='')
        self.filename.configure(text=name)
        self.set_busy(False)

    def clear_image(self):
        self.image = None
        self.image_name = ''
        self.image_label.configure(image=None, text='No image selected')
        self.preview = None
        self.filename.configure(text='')
        self.set_busy(self.busy)

    # <summary>
    # Capture a single webcam frame. No continuous recording is performed.
    # </summary>
    def capture_image(self):
        if self.busy:
            return
        self.set_busy(True)
        self.status.configure(text='Capturing webcam image...')
        threading.Thread(target=self.camera_worker, daemon=True).start()

    def camera_worker(self):
        camera = None
        try:
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                raise RuntimeError('Could not open webcam.')
            # Give the camera a few frames to adjust exposure.
            frame = None
            for _ in range(10):
                ok, candidate = camera.read()
                if ok:
                    frame = candidate
            if frame is None:
                raise RuntimeError('Could not capture a frame.')
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.results.put(('camera', Image.fromarray(rgb)))
        except Exception as error:
            self.results.put(('error', str(error)))
        finally:
            if camera is not None:
                camera.release()

    def clear_chat(self):
        self.messages = [SYSTEM_MESSAGE.copy()]
        self.chat_box.configure(state='normal')
        self.chat_box.delete('1.0', 'end')
        self.chat_box.configure(state='disabled')
        self.clear_image()
        self.append_chat('Started a new conversation.\n\n')

    # <summary>
    # Convert an attached image into a data URL for the local vision API.
    # </summary>
    def send_message(self, event=None):
        if self.busy or not self.model_id:
            return
        text = self.message_entry.get().strip()
        if not text and self.image is None:
            return
        text = text or 'Describe this image.'
        content = text
        if self.image is not None and self.vision:
            buffer = io.BytesIO()
            self.image.save(buffer, format='JPEG', quality=90)
            encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
            content = [{'type': 'text', 'text': text}, {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + encoded}}]
            self.append_chat(f'Attached image: {self.image_name}\n')
        self.append_chat(f'You: {text}\n\n')
        self.message_entry.delete(0, 'end')
        # Keep recent text history, but avoid repeatedly sending old images.
        user_message = {'role': 'user', 'content': content}
        recent = [self.messages[0]] + self.messages[1:][-6:] + [user_message]
        self.set_busy(True)
        self.status.configure(text='AI is thinking...')
        threading.Thread(target=self.generate_worker, args=(self.model_id, recent, text), daemon=True).start()

    # <summary>
    # Send the request and measure end-to-end response time.
    # </summary>
    def generate_worker(self, model_id, messages, user_text):
        try:
            start = time.perf_counter()
            response = requests.post(SERVER + '/v1/chat/completions', json={'model': model_id, 'messages': messages, 'max_tokens': 512, 'temperature': 0.7, 'stream': False}, timeout=(10, 180))
            if not response.ok:
                raise RuntimeError(f'HTTP {response.status_code}: {response.text[:800]}')
            data = response.json()
            elapsed = time.perf_counter() - start
            answer = data['choices'][0]['message'].get('content') or ''
            tokens = data.get('usage', {}).get('completion_tokens')
            self.results.put(('answer', (user_text, answer, elapsed, tokens)))
        except Exception as error:
            self.results.put(('error', str(error)))

    # <summary>
    # Process worker results safely from the main GUI thread.
    # </summary>
    def check_results(self):
        try:
            while True:
                kind, value = self.results.get_nowait()
                if kind == 'connected':
                    model_id, vision = value
                    if self.model_id != model_id:
                        self.messages = [SYSTEM_MESSAGE.copy()]
                        self.clear_image()
                    self.model_id, self.vision = model_id, vision
                    if not vision:
                        self.clear_image()
                    self.status.configure(text='Connected | ' + ('Vision + Text' if vision else 'Text only'))
                    self.append_chat(f'Connected: {model_id}\n\n')
                elif kind == 'camera':
                    self.set_image(value, 'Webcam capture')
                    self.status.configure(text='Webcam image ready')
                elif kind == 'answer':
                    text, answer, elapsed, tokens = value
                    self.messages.extend([{'role': 'user', 'content': text}, {'role': 'assistant', 'content': answer}])
                    self.append_chat(f'AI ({self.model_id}):\n{answer}\n\n----- Performance Results -----\nResponse time: {elapsed:.2f} seconds\n')
                    if tokens is not None:
                        self.append_chat(f'Output tokens: {tokens}\nAverage output speed: {tokens / max(elapsed, 0.000001):.2f} tokens/sec\n')
                    self.append_chat('--------------------------------\n\n')
                    self.status.configure(text=f'Ready | Last: {elapsed:.2f}s')
                else:
                    if kind == 'connection_error':
                        self.model_id = None
                        self.vision = False
                    self.append_chat(f'Error: {value}\n\n')
                    self.status.configure(text='Error - check chat')
                self.set_busy(False)
        except queue.Empty:
            pass
        self.after(100, self.check_results)


# Start the application and keep the GUI event loop running.
if __name__ == '__main__':
    app = LocalAIAssistant()
    app.mainloop()
