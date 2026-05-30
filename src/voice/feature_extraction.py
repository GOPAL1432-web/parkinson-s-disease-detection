import librosa
import numpy as np
import noisereduce as nr


def extract_voice_features(file_path):

    # -----------------------------
    # LOAD AUDIO
    # -----------------------------
    y, sr = librosa.load(file_path, sr=22050)

    # -----------------------------
    # REMOVE SILENCE
    # -----------------------------
    y, _ = librosa.effects.trim(y)

    # -----------------------------
    # NOISE REDUCTION
    # -----------------------------
    y = nr.reduce_noise(y=y, sr=sr)

    # -----------------------------
    # NORMALIZATION
    # -----------------------------
    y = librosa.util.normalize(y)

    features = []

    # ==================================================
    # 1. MFCC FEATURES
    # ==================================================
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=40
    )

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    features.extend(mfcc_mean)
    features.extend(mfcc_std)

    # ==================================================
    # 2. DELTA MFCC
    # ==================================================
    delta_mfcc = librosa.feature.delta(mfcc)

    features.extend(np.mean(delta_mfcc, axis=1))
    features.extend(np.std(delta_mfcc, axis=1))

    # ==================================================
    # 3. DELTA-DELTA MFCC
    # ==================================================
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)

    features.extend(np.mean(delta2_mfcc, axis=1))
    features.extend(np.std(delta2_mfcc, axis=1))

    # ==================================================
    # 4. CHROMA FEATURES
    # ==================================================
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    features.extend(np.mean(chroma, axis=1))
    features.extend(np.std(chroma, axis=1))

    # ==================================================
    # 5. MEL SPECTROGRAM
    # ==================================================
    mel = librosa.feature.melspectrogram(y=y, sr=sr)

    mel_db = librosa.power_to_db(mel)

    features.extend(np.mean(mel_db, axis=1))
    features.extend(np.std(mel_db, axis=1))

    # ==================================================
    # 6. SPECTRAL CONTRAST
    # ==================================================
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    features.extend(np.mean(contrast, axis=1))
    features.extend(np.std(contrast, axis=1))

    # ==================================================
    # 7. TONNETZ FEATURES
    # ==================================================
    tonnetz = librosa.feature.tonnetz(y=y, sr=sr)

    features.extend(np.mean(tonnetz, axis=1))
    features.extend(np.std(tonnetz, axis=1))

    # ==================================================
    # 8. ZERO CROSSING RATE
    # ==================================================
    zcr = librosa.feature.zero_crossing_rate(y)

    features.append(np.mean(zcr))
    features.append(np.std(zcr))

    # ==================================================
    # 9. RMS ENERGY
    # ==================================================
    rms = librosa.feature.rms(y=y)

    features.append(np.mean(rms))
    features.append(np.std(rms))

    # ==================================================
    # 10. SPECTRAL CENTROID
    # ==================================================
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)

    features.append(np.mean(centroid))
    features.append(np.std(centroid))

    # ==================================================
    # 11. SPECTRAL BANDWIDTH
    # ==================================================
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)

    features.append(np.mean(bandwidth))
    features.append(np.std(bandwidth))

    # ==================================================
    # 12. PITCH FEATURES
    # ==================================================
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)

    pitch_values = pitches[pitches > 0]

    if len(pitch_values) > 0:
        features.append(np.mean(pitch_values))
        features.append(np.std(pitch_values))
    else:
        features.append(0)
        features.append(0)

    # -----------------------------
    # FINAL FEATURE ARRAY
    # -----------------------------
    return np.array(features, dtype=np.float32)