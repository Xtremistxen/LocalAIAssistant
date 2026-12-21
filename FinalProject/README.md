# Dungeon Oracle — Maze AI Companion

A local Python assistant that generates fantasy maze hints and suggested missions
from game state. Existing chat, avatars, vision, performance metrics and
personality-based Windows speech are preserved.

## Start on Windows

Extract the FinalProject folder into the existing LocalAIAssistant directory.
Keep Models, Backend and .venv in the parent directory. Run from PowerShell:

```powershell
cd "C:\Users\BooBy\Documents\LocalAIAssistant"
.\.venv\Scripts\python.exe .\FinalProject\main_final.py
```

Select Dolphin Qwen 3B, choose GPU (CPU/Hybrid if memory is limited), click Load
Model, then Start Game Link. The window's How to use button explains the workflow.
Only one model is loaded at once; close older versions before launching this one.

## Local integration contract

- GET http://127.0.0.1:8765/health confirms the bridge is listening (not model readiness).
- POST http://127.0.0.1:8765/quest takes JSON:
  `{"level":"Maze1","event":"Player entered the maze","health":100,"request":"mission"}`
- Required: level and event (nonempty strings). Optional: health and enemies_remaining
  (nonnegative integers), request (mission, default, or hint).
- Success: HTTP 200 with answer, level, request and seconds.
- 400: invalid input. 503: not loaded or busy. 502: model error. 504: timed out.
- Set the game client's HTTP timeout to at least 95 seconds.
- The bridge listens only on localhost, and accepts one inference request at a time.
- This is a local single-player prototype, not a multiplayer or internet service.
- The AI returns descriptive objectives/hints; it does not execute actions or modify
  authoritative gameplay. Game integration is the next development step.

Example PowerShell test after loading the model and starting Game Link:

```powershell
$body = @{level="Maze1"; event="Player entered the maze. Enemies patrol the corridors."; health=100; request="mission"} | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8765/quest" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 95
```

## Dependencies

The existing virtual environment supplies customtkinter, opencv-python, Pillow,
requests, numpy and pyttsx3. The existing standalone llama-server backend and
downloaded GGUF models are not redistributed. game_bridge.py uses only standard
library modules.

## Offline protocol test (no model required)

```powershell
cd FinalProject
..\.venv\Scripts\python.exe -m unittest -v test_game_bridge
```

Tests check health, validation and single-request behavior against simulated
model results. Windows GUI and actual Unreal integration require testing on the
target machine.
