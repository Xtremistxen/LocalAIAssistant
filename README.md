# Local AI Assistant

## Overview

A local AI assistant developed in Python using CustomTkinter and llama.cpp. The application supports text conversations, image recognition, and GPU-accelerated inference without relying on cloud services.

## Features

- Local GGUF language model support
- CPU, GPU, and Hybrid processing
- Automatic model loading and switching
- Automatic server startup and shutdown
- Image upload and preview
- AI-powered image recognition
- Webcam capture support (untested)
- Adjustable context size, temperature, and output tokens
- Response time and token performance measurements
- Detailed XML-style code comments

## Development Environment

- Windows
- Python 3.11.9
- AMD Ryzen 9 5900X
- 32 GB DDR4 RAM
- NVIDIA GeForce RTX 4060 (8 GB VRAM)
- CUDA Toolkit 12.4
- Visual Studio Code
- GitKraken

## Models Tested

- Dolphin 3.0 Qwen 2.5 3B
- Dolphin 3.0 Llama 3.1 8B
- Vicuna 13B v1.5
- DeepCoder 14B Preview
- LiquidAI LFM2.5-VL-3B

## Installation

1. Clone this repository.
2. Install Python 3.11.
3. Create a Python virtual environment.
4. Install the dependencies from requirements.txt.
5. Download the standalone llama.cpp CUDA backend (build 13467) and matching CUDA runtime libraries.
6. Extract the backend into Backend/llama-b13467-bin-win-cuda-12.4-x64/.
7. Create a Models folder and download compatible GGUF model files.
8. For vision support, download LFM2.5-VL-3B-Q4_K_M.gguf and mmproj-LFM2.5-VL-3B-Q8_0.gguf into Models/Vision/.

## Running the Application

Run main_vision_managed.py using the Python virtual environment.

Select a model, choose a processing mode, and click Load Model.

## Project Goals

This project was developed as part of my Deep Learning coursework. My long-term goal is to integrate local AI into my Unreal Engine multiplayer game, The Dungeon That LIED, allowing AI to communicate with players and generate dynamic missions.

## Notes

Model files, virtual environments, and backend binaries are excluded from this repository due to their large file sizes.

## Resources

- https://github.com/ggml-org/llama.cpp
- https://huggingface.co/ProfessorH
- https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF

## Author

Robert Montgomery