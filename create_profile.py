"""Створення голосових профілів користувачів на основі записаних аудіозразків."""

import os
import torch
import sounddevice as sd
import numpy as np
from speechbrain.inference.speaker import EncoderClassifier

# Завантажуємо модель
spk_classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="tmp_model"
)


def record_and_create_profile(speaker_name, samples_count=5):
    os.makedirs("speaker_profiles", exist_ok=True)
    embeddings_list = []

    print(f"\n🎙 Створення профілю для: {speaker_name}")
    print(f"Вам потрібно буде вимовити фразу {samples_count} разів для кращої точності.")

    for i in range(samples_count):
        input(f"\nНатисніть Enter та вимовте фразу (наприклад: 'Гей, домівко!') [{i + 1}/{samples_count}]...")

        # Запис 3 секунд аудіо
        audio = sd.rec(int(3 * 16000), samplerate=16000, channels=1, dtype='float32')
        sd.wait()

        audio_signal = audio[:, 0]

        # Нормалізація аудіосигналу перед отриманням голосового вектора.
        audio_signal = audio_signal - np.mean(audio_signal)
        max_val = np.max(np.abs(audio_signal))
        if max_val > 0:
            audio_signal /= max_val

        signal = torch.from_numpy(audio_signal).float().unsqueeze(0)

        with torch.no_grad():
            emb = spk_classifier.encode_batch(signal)
            emb_norm = torch.nn.functional.normalize(emb, p=2, dim=-1).squeeze()
            embeddings_list.append(emb_norm)

        print("✅ Запис збережено!")

    # Усереднюємо записи в один якісний вектор
    mean_embedding = torch.stack(embeddings_list).mean(dim=0)
    mean_embedding = torch.nn.functional.normalize(mean_embedding, p=2, dim=0)

    save_path = os.path.join("speaker_profiles", f"{speaker_name}.pt")
    torch.save(mean_embedding, save_path)
    print(f"\n🎉 Профіль '{speaker_name}' успішно збережено в {save_path}!")


if __name__ == "__main__":
    name = input("Введіть ім'я спікера (англійською або українською, наприклад: Катерина): ").strip()
    if name:
        record_and_create_profile(name)