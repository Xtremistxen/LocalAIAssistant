"""Local Windows speech helper. Run in a separate Python process."""
import json
import sys
from pathlib import Path

# <summary>
# Keep Windows speech initialization and playback in a child process.
# The parent can stop it without interrupting local model generation.
# </summary>
def main():
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    import pyttsx3
    engine = pyttsx3.init()
    try:
        if request["action"] == "voices":
            voices = [{"id": str(voice.id), "name": str(voice.name)}
                      for voice in engine.getProperty("voices")]
            print("TTS_RESULT:" + json.dumps(voices, ensure_ascii=True), flush=True)
        elif request["action"] == "speak":
            voice = request.get("voice")
            if voice:
                engine.setProperty("voice", voice)
            rate = int(request["rate"])
            engine.setProperty("volume", 1.0)
            effect = request.get("effect", "Clean")
            if effect == "Clean":
                # Direct speech preserves the original, proven functionality.
                engine.setProperty("rate", rate)
                engine.say(request["text"])
                engine.runAndWait()
            else:
                # Synthesize locally, then process the WAV before playing it.
                # Files live in a parent-managed temporary directory.
                from voice_effects import pitch_factor, render_effect_file
                import winsound
                strength = request.get("strength", "Medium")
                factor = pitch_factor(effect, strength)
                engine.setProperty("rate", max(80, min(300, round(rate / factor))))
                directory = Path(request["working_dir"])
                dry, wet = directory / "speech_original.wav", directory / "speech_effect.wav"
                engine.save_to_file(request["text"], str(dry))
                engine.runAndWait()
                engine.stop()
                render_effect_file(dry, wet, effect, strength)
                winsound.PlaySound(str(wet), winsound.SND_FILENAME)
        else:
            raise ValueError("Unknown speech action.")
    finally:
        engine.stop()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Speech helper: {error}", file=sys.stderr)
        sys.exit(1)

