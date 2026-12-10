"""Створення голосових профілів користувачів із готових аудіофайлів."""

import os
import torch
import numpy as np
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

# Завантаження моделі розпізнавання мовців ECAPA-TDNN.
spk_classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="tmp_model"
)

def create_profile_from_audio_file(speaker_name, file_path):
    os.makedirs("speaker_profiles", exist_ok=True)

    if not os.path.exists(file_path):
        print(f"❌ Файл {file_path} не знайдено!")
        return

    # Завантаження аудіофайлу.
    signal, fs = torchaudio.load(file_path)

    # Перетворення багатоканального аудіосигналу на одноканальний.
    if signal.shape[0] > 1:
        signal = torch.mean(signal, dim=0, keepdim=True)

    # Передискретизація аудіосигналу до 16000 Гц.
    if fs != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
        signal = resampler(signal)

    audio_signal = signal.squeeze().numpy()

    # Нормалізація аудіосигналу перед отриманням голосового вектора.
    audio_signal = audio_signal - np.mean(audio_signal)
    max_val = np.max(np.abs(audio_signal))
    if max_val > 0:
        audio_signal /= max_val

    tensor_signal = torch.from_numpy(audio_signal).float().unsqueeze(0)

    with torch.no_grad():
        emb = spk_classifier.encode_batch(tensor_signal)
        emb_norm = torch.nn.functional.normalize(emb, p=2, dim=-1).squeeze()

    save_path = os.path.join("speaker_profiles", f"{speaker_name}.pt")
    torch.save(emb_norm, save_path)
    print(f"🎉 Голосовий профіль '{speaker_name}' успішно створено та збережено в {save_path}!")

if __name__ == "__main__":
    name = input("Введіть ім'я мовця: ").strip()
    file_path = input("Введіть шлях до аудіофайлу: ").strip()

    if name and file_path:
        create_profile_from_audio_file(name, file_path)