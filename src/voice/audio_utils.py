from pydub import AudioSegment
import os

def convert_to_wav(input_path):
    if input_path.endswith(".wav"):
        return input_path

    output_path = input_path.replace(".mp3", ".wav").replace(".mp4", ".wav")

    audio = AudioSegment.from_file(input_path)
    audio.export(output_path, format="wav")

    return output_path