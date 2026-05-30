import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np
import time
import os


def record_audio(
    filename="recorded.wav",
    duration=8,
    fs=22050
):

    print("\n🎤 Voice Recording Started")
    print("📢 Please speak clearly...")
    print("🔇 Keep background noise low")

    # -----------------------------
    # COUNTDOWN
    # -----------------------------
    for i in range(3, 0, -1):
        print(f"Recording starts in {i}...")
        time.sleep(1)

    print("🎙️ Recording NOW...\n")

    # -----------------------------
    # RECORD AUDIO
    # -----------------------------
    recording = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype='float32'
    )

    # Wait until recording completes
    sd.wait()

    print("✅ Recording Completed")

    # -----------------------------
    # NORMALIZE AUDIO
    # -----------------------------
    recording = np.squeeze(recording)

    max_val = np.max(np.abs(recording))

    if max_val > 0:
        recording = recording / max_val

    # -----------------------------
    # CONVERT TO INT16
    # -----------------------------
    recording_int16 = np.int16(recording * 32767)

    # -----------------------------
    # CREATE DIRECTORY IF NEEDED
    # -----------------------------
    os.makedirs("recordings", exist_ok=True)

    filepath = os.path.join("recordings", filename)

    # -----------------------------
    # SAVE FILE
    # -----------------------------
    write(filepath, fs, recording_int16)

    print(f"💾 Audio saved at: {filepath}")

    return filepath


# -----------------------------
# TEST
# -----------------------------
