# Модуль виявлення ключового слова активації «Домівко».

import torch
import torch.nn as nn
import numpy as np
import librosa
import sounddevice as sd

# Архітектури згорткових нейронних мереж.
class WakeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3)
        self.fc1 = nn.Linear(1248, 64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


class WakeCNNv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)


# Завантаження навчених моделей.
device = torch.device("cpu")

model_v1 = WakeCNN()
model_v1.load_state_dict(torch.load("wake_cnn.pt", map_location=device))
model_v1.eval()

model_v2 = WakeCNNv2()
model_v2.load_state_dict(torch.load("wake_cnn_v2.pt", map_location=device))
model_v2.eval()

model_ft = WakeCNNv2()
model_ft.load_state_dict(torch.load("wake_cnn_v2_finetuned.pt", map_location=device))
model_ft.eval()

model_combined = WakeCNNv2()
model_combined.load_state_dict(torch.load("wake_cnn_v2_combined.pt", map_location=device))
model_combined.eval()


# Попереднє оброблення аудіосигналу та класифікація.
def prepare_audio(samples, sr=16000):
    if samples is None or len(samples) == 0 or not np.isfinite(samples).all():
        print("⚠️ Попередження: некоректний аудіосигнал, повертаю порожній MFCC.")
        return torch.zeros((1, 1, 20, 60), dtype=torch.float32)

    max_val = np.max(np.abs(samples)) + 1e-6
    samples = samples / max_val
    samples = np.clip(samples, -1.0, 1.0)

    mfcc = librosa.feature.mfcc(y=samples, sr=sr, n_mfcc=20)
    mfcc = mfcc[:, :60]
    if mfcc.shape[1] < 60:
        pad = np.zeros((20, 60 - mfcc.shape[1]))
        mfcc = np.hstack((mfcc, pad))

    mfcc = mfcc[np.newaxis, np.newaxis, :, :]
    return torch.tensor(mfcc, dtype=torch.float32)


def predict_prob(model, tensor):
    with torch.no_grad():
        out = model(tensor)
        return torch.softmax(out, dim=1)[0][1].item()


def _wake_detected(p_v1, p_v2, p_ft, p_comb):
    # Виявлення ключового слова за результатами ансамблю CNN.
    if (p_v1 > 0.9 and (p_v2 > 0.9 or p_ft > 0.5 or p_comb > 0.5)):
        return True
    elif (
        (p_v2 > 0.7 and (p_v1 > 0.9 or p_ft > 0.5 or p_comb > 0.5))
        or (p_ft > 0.6 and (p_v2 > 0.6 or p_v1 > 0.8 or p_comb > 0.5))
        or p_comb > 0.7
    ):
        print("Ключове слово розпізнано.")
        return True

    return False


def detect_wake_word_stream(chunk_duration=0.25, window_duration=3.0, sr=16000):
    # Виявлення ключового слова методом ковзного аудіовікна.
    chunk_size = int(chunk_duration * sr)
    window_size = int(window_duration * sr)
    audio_buffer = np.zeros(window_size, dtype=np.float32)

    print("🎧 Очікую ключове слово безперервно...")

    with sd.InputStream(
        samplerate=sr,
        channels=1,
        dtype="float32",
        blocksize=chunk_size
    ) as stream:
        while True:
            chunk, overflowed = stream.read(chunk_size)
            chunk = chunk[:, 0]

            # Оновлення ковзного аудіовікна.
            audio_buffer = np.concatenate((audio_buffer[len(chunk):], chunk))

            # Фільтрація аудіосигналу за рівнем RMS.
            rms = np.sqrt(np.mean(audio_buffer**2))
            if rms < 0.008:  # Фільтрація аудіосигналу за рівнем RMS.
                continue

            tensor = prepare_audio(audio_buffer, sr=sr)

            p_v1 = predict_prob(model_v1, tensor)
            p_v2 = predict_prob(model_v2, tensor)
            p_ft = predict_prob(model_ft, tensor)
            p_comb = predict_prob(model_combined, tensor)

            if _wake_detected(p_v1, p_v2, p_ft, p_comb):
                print(
                    f"🔎 Ймовірності: "
                    f"v1={p_v1:.2f}, v2={p_v2:.2f}, "
                    f"ft={p_ft:.2f}, comb={p_comb:.2f}\n"
                )
                return audio_buffer.copy()


if __name__ == "__main__":
    while True:
        audio = detect_wake_word_stream()
        tensor = prepare_audio(audio)

        p_v1 = predict_prob(model_v1, tensor)
        p_v2 = predict_prob(model_v2, tensor)
        p_ft = predict_prob(model_ft, tensor)
        p_comb = predict_prob(model_combined, tensor)

        print("\n🔎 Ймовірності:")
        print(f"v1           → {p_v1:.2f}")
        print(f"v2           → {p_v2:.2f}")
        print(f"v2_finetuned → {p_ft:.2f}")
        print(f"v2_combined  → {p_comb:.2f}")
