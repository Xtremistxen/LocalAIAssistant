"""Lightweight original character sound effects for local PCM speech."""
import wave
import numpy as np

# Pitch in semitones, darkening amount, mechanical modulation depth,
# modulation frequency in Hz, and (delay seconds, wet gain) reflections.
PROFILES = {
    "Dungeon Oracle": (-4.0, .26, .19, 48, ((.047, .16), (.115, .13), (.213, .09), (.34, .055))),
    "Sarcastic Minion": (3.5, 0.0, .10, 63, ((.026, .08),)),
    "Game Developer": (0.4, 0.0, 0.0, 48, ()),
    "Professor": (-1.6, .08, 0.0, 48, ((.066, .06),)),
    "Friendly Assistant": (1.2, 0.0, 0.0, 48, ((.035, .025),)),
}
STRENGTHS = {"Low": .5, "Medium": 1.0, "High": 1.35}


def pitch_factor(profile, strength):
    """Compute the sample-resampling ratio for a selected character."""
    return 2.0 ** (PROFILES[profile][0] * STRENGTHS[strength] / 12.0)


def read_pcm(path):
    """Read a standard uncompressed PCM WAV from the Windows speech engine."""
    with wave.open(str(path), "rb") as wav:
        channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if not raw or not rate or not channels:
        raise ValueError("The speech engine produced an empty WAV.")
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif width == 3:
        values = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = values[:, 0] | (values[:, 1] << 8) | (values[:, 2] << 16)
        ints = (ints ^ 0x800000) - 0x800000
        data = ints.astype(np.float32) / 8388608
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648
    else:
        raise ValueError("Unsupported PCM sample width.")
    return data.reshape(-1, channels).mean(axis=1), rate


def apply_effects(samples, sample_rate, profile, strength):
    """Pitch, soften, modulate and add short reflections entirely on CPU."""
    factor = pitch_factor(profile, strength)
    _, dark, mod, frequency, echoes = PROFILES[profile]
    intensity = STRENGTHS[strength]
    # Pitch shifting via resampling changes duration as well; the speech
    # engine is compensated before synthesis to keep the intended pace close.
    if len(samples) < 2:
        raise ValueError("Not enough audio samples.")
    sample_positions = np.arange(0, len(samples), factor, dtype=np.float64)
    shifted = np.interp(sample_positions, np.arange(len(samples)), samples).astype(np.float32)

    if dark:
        # A small moving-average blend softens the high frequencies without
        # muffling intelligibility. The clean component remains dominant.
        window = max(3, int(sample_rate / 2800))
        if window > len(shifted):
            window = len(shifted)
        softened = np.convolve(shifted, np.ones(window, dtype=np.float32) / window, mode="same")
        blend = min(.55, dark * intensity)
        shifted = (1 - blend) * shifted + blend * softened

    if mod:
        # Light amplitude modulation produces a metallic texture; no abrupt
        # pulses or harsh clipping. The unmodulated speech remains audible.
        depth = min(.36, mod * intensity)
        phase = 2 * np.pi * frequency * np.arange(len(shifted), dtype=np.float32) / sample_rate
        shifted = shifted * (1 - depth + depth * np.sin(phase))

    # Add damped short echoes (a lightweight room simulation). Leave enough
    # silence at the end so a reflection is never abruptly cut off.
    tail = max((round(delay * sample_rate) for delay, _ in echoes), default=0)
    output = np.zeros(len(shifted) + tail, dtype=np.float32)
    output[:len(shifted)] = shifted
    for delay, gain in echoes:
        offset = round(delay * sample_rate)
        output[offset:offset + len(shifted)] += shifted * (gain * intensity)
    peak = float(np.max(np.abs(output)))
    if peak > .90:
        output *= .90 / peak
    return output


def render_effect_file(source, destination, profile, strength):
    samples, rate = read_pcm(source)
    processed = apply_effects(samples, rate, profile, strength)
    pcm = (np.clip(processed, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(destination), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())
