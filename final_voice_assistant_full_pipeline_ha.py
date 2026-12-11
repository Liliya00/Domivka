import os
import time
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import pandas as pd
import numpy as np
import speech_recognition as sr
import pymorphy3
from home_assistant_client import (
    execute_light_action, execute_ac_action, execute_tv_action, is_physical_device,
)
from PyQt5 import QtCore

from PyQt5.QtMultimedia import QSoundEffect
from PyQt5.QtCore import QUrl

from speechbrain.inference.speaker import EncoderClassifier

from database import (
    init_db,
    log_command,
    log_device_state,
    resolve_device,
    register_speaker,
    get_latest_device_state_by_id,
    log_manual_device_action
)

# Ініціалізація бази даних незалежно від графічного інтерфейсу.
init_db()



def play_sound_qt(file_path):
    sound = QSoundEffect()
    sound.setSource(QUrl.fromLocalFile(os.path.abspath(file_path)))
    sound.setVolume(0.9)
    sound.play()
    while sound.isPlaying():
        QtCore.QCoreApplication.processEvents()

SIMULATED_SOUNDS = {
    "пилосос": "sounds/vacuum.wav",
    "музик": "sounds/music.wav",
    "пральн": "sounds/washing.wav",
    "посудомийн": "sounds/dishwasher.wav",
    "бойлер": "sounds/boiler.wav",

    "штор": {
        "open": "sounds/curtains_open.wav",
        "close": "sounds/curtains_close.wav"
    },
    "двер": {
        "open": "sounds/door_open.wav",
        "close": "sounds/door_close.wav"
    },
    "вікн": {
        "open": "sounds/window_open.wav",
        "close": "sounds/window_close.wav"
    }
}

from sentence_transformers import SentenceTransformer, util
from wake_word_detector import detect_wake_word_stream

DEVICE_FORMS = {
    "Світло": "світло",
    "Телевізор": "телевізор",
    "Штори": "штор",
    "Робот-пилосос": "пилосос",
    "Кондиціонер": "кондиціонер",
    "Двері": "двер",
    "Вікно": "вікн",
    "Музика": "музик",
    "Посудомийна машина": "посудомийн",
    "Пральна машина": "пральн",
    "Бойлер": "бойлер"
}

# Завантаження набору команд та формування семантичних представлень
df = pd.read_csv("home_assistant_intents.csv")
df = df.rename(columns={df.columns[0]: "intent", df.columns[1]: "phrase"})

csv_phrases = df["phrase"].str.lower().tolist()
csv_intents = df["intent"].tolist()

sem_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
semantic_embeddings = sem_model.encode(csv_phrases, convert_to_tensor=True)

morph = pymorphy3.MorphAnalyzer()
def lemmatize_text(text): return " ".join([morph.parse(t)[0].normal_form for t in text.split()])

room_keywords = {
    "вітальн": "Вітальня",
    "кухн": "Кухня",
    "спальн": "Спальня",
    "ванн": "Ванна"
}

def extract_room(text):
    for stem, room in room_keywords.items():
        if stem in text:
            return room
    return "Невідомо"

def classify_intent(text):
    cleaned = text.lower().strip()
    lem = lemmatize_text(cleaned)

    if cleaned in csv_phrases:
        idx = csv_phrases.index(cleaned)
        return csv_intents[idx], 1.0, "CSV match"

    sem_emb = sem_model.encode(cleaned, convert_to_tensor=True)
    cos_scores = util.cos_sim(sem_emb, semantic_embeddings)[0]
    sem_idx = torch.argmax(cos_scores).item()
    sem_conf = float(cos_scores[sem_idx])
    sem_intent = csv_intents[sem_idx]

    if sem_conf > 0.6:
        fallback_intent, _, _ = classify_fallback(lem)
        if fallback_intent != "unknown":
            return fallback_intent, 1.0, "Forced Fallback over Semantic"
        return sem_intent, sem_conf, "Semantic Search"

    fallback_intent, _, _ = classify_fallback(lem)
    return fallback_intent, 1.0 if fallback_intent != "unknown" else 0.0, "Fallback" if fallback_intent != "unknown" else "None"

def classify_fallback(lem):
    if ("відкр" in lem or "відчин" in lem) and "вікн" in lem: return "Відкриття вікна", 1.0, "Fallback"
    elif ("закр" in lem or "зачин" in lem) and "вікн" in lem: return "Закриття вікна", 1.0, "Fallback"
    elif ("відкр" in lem or "відчин" in lem) and "штор" in lem: return "Відкриття штор", 1.0, "Fallback"
    elif ("закр" in lem or "зачин" in lem) and "штор" in lem: return "Закриття штор", 1.0, "Fallback"
    elif ("відкр" in lem or "відчин" in lem) and "двер" in lem: return "Відкриття дверей", 1.0, "Fallback"
    elif ("закр" in lem or "зачин" in lem) and "двер" in lem: return "Закриття дверей", 1.0, "Fallback"
    elif ("увімк" in lem or "вкл" in lem) and "світл" in lem: return "Увімкнення світла", 1.0, "Fallback"
    elif ("вимк" in lem or "викл" in lem) and "світл" in lem: return "Вимкнення світла", 1.0, "Fallback"
    elif ("увімк" in lem or "вкл" in lem) and "телевіз" in lem: return "Увімкнення телевізора", 1.0, "Fallback"
    elif ("вимк" in lem or "викл" in lem) and "телевіз" in lem: return "Вимкнення телевізора", 1.0, "Fallback"
    elif ("увімк" in lem or "вкл" in lem) and "конди" in lem: return "Увімкнення кондиціонера", 1.0, "Fallback"
    elif ("вимк" in lem or "викл" in lem) and "конди" in lem: return "Вимкнення кондиціонера", 1.0, "Fallback"
    elif ("увімк" in lem or "вкл" in lem) and "бойлер" in lem: return "Увімкнення бойлера", 1.0, "Fallback"
    elif ("вимк" in lem or "викл" in lem or "зупин" in lem) and "бойлер" in lem: return "Вимкнення бойлера", 1.0, "Fallback"
    elif ("увімк" in lem or "вкл" in lem) and "музик" in lem: return "Увімкнення музики", 1.0, "Fallback"
    elif ("вимк" in lem or "викл" in lem) and "музик" in lem: return "Вимкнення музики", 1.0, "Fallback"
    elif ("увімк" in lem or "вкл" in lem) and "пилосос" in lem: return "Увімкнення робота-пилососа", 1.0, "Fallback"
    elif ("вимк" in lem or "викл" in lem) and "пилосос" in lem: return "Вимкнення робота-пилососа", 1.0, "Fallback"
    elif ("увімк" in lem or "вкл" in lem) and "посудомийн" in lem: return "Увімкнення посудомийної машини", 1.0, "Fallback"
    elif ("вимк" in lem or "викл" in lem) and "посудомийн" in lem: return "Вимкнення посудомийної машини", 1.0, "Fallback"
    elif ("увімк" in lem or "вкл" in lem) and "пральн" in lem: return "Увімкнення пральної машини", 1.0, "Fallback"
    elif ("вимк" in lem or "викл" in lem) and "пральн" in lem: return "Вимкнення пральної машини", 1.0, "Fallback"
    return "unknown", 0.0, "None"

# ===== Ідентифікація спікера =====

print("🧠 Завантажую модель SpeechBrain для ідентифікації спікерів...")
spk_classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="tmp_model"
)

def register_speaker_profile(name, audio_samples, role="user", is_guest=False):
"""Формування голосового профілю мовця та його реєстрація в БД.
Голосові зразки з частотою дискретизації 16 кГц
зберігаються у вигляді векторних представлень ECAPA-TDNN.
"""
    name = (name or "").strip()
    if not name:
        raise ValueError("Ім'я мовця не може бути порожнім")
    samples = [np.asarray(a, dtype=np.float32) for a in (audio_samples or [])
               if a is not None and len(a) > 0]
    if len(samples) < 3:
        raise ValueError("Для реєстрації потрібно щонайменше 3 голосові зразки")

    os.makedirs("speaker_profiles", exist_ok=True)
    safe_name = "_".join(name.split())
    profile_path = os.path.abspath(os.path.join("speaker_profiles", f"{safe_name}.pt"))
    embeddings = []

    for audio_np in samples:
        audio_np = audio_np - np.mean(audio_np)
        max_val = np.max(np.abs(audio_np))
        if max_val > 0:
            audio_np = audio_np / max_val
        signal = torch.from_numpy(audio_np).float().unsqueeze(0)
        with torch.no_grad():
            emb = spk_classifier.encode_batch(signal)
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1).squeeze()
            embeddings.append(emb.cpu())

    torch.save(torch.stack(embeddings), profile_path)
    speaker_id = register_speaker(
        name=name, profile_path=profile_path, role=role, is_guest=is_guest
    )
    print(f"👤 Зареєстровано мовця: {name}, профіль: {profile_path}")
    return {"speaker_id": speaker_id, "name": name, "profile_path": profile_path}

def identify_speaker_from_audio(audio_np, threshold=0.30):
    #Ідентифікація мовця за векторним представленням голосового сигналу.
    profiles_dir = "speaker_profiles"

    if audio_np is None or len(audio_np) == 0:
        return "Гість"

    if not os.path.exists(profiles_dir):
        print("⚠️ Папка speaker_profiles не знайдена -> Гість")
        return "Гість"

    audio_np = np.asarray(audio_np, dtype=np.float32)
    audio_np = audio_np - np.mean(audio_np)

    max_val = np.max(np.abs(audio_np))
    if max_val > 0:
        audio_np = audio_np / max_val

    signal = torch.from_numpy(audio_np).float().unsqueeze(0)

    with torch.no_grad():
        embeddings = spk_classifier.encode_batch(signal)
        current_emb = torch.nn.functional.normalize(
            embeddings, p=2, dim=-1
        ).squeeze()

    best_speaker = "Гість"
    max_sim = -1.0

    profile_files = [
        f for f in os.listdir(profiles_dir)
        if f.endswith(".pt")
    ]

    if not profile_files:
        print("⚠️ Профілів спікерів немає -> Гість")
        return "Гість"

    for file in profile_files:
        speaker_name = file[:-3]
        profile_path = os.path.join(profiles_dir, file)

        try:
            known_emb = torch.load(profile_path, map_location="cpu")
            known_emb = known_emb.float()

            if known_emb.dim() > 1:
                sims = torch.nn.functional.cosine_similarity(
                    current_emb.unsqueeze(0), known_emb, dim=1
                )
                sim = sims.max().item()
            else:
                known_emb = torch.nn.functional.normalize(
                    known_emb, p=2, dim=0
                )
                sim = torch.nn.functional.cosine_similarity(
                    current_emb, known_emb, dim=0
                ).item()

            print(f"👤 {speaker_name}: similarity = {sim:.3f}")

            if sim > max_sim:
                max_sim = sim
                best_speaker = speaker_name

        except Exception as e:
            print(f"⚠️ Не вдалося прочитати профіль {file}: {e}")

    result = best_speaker if max_sim >= threshold else "Гість"
    print(
        f"🔍 Найкращий збіг: {max_sim:.3f} "
        f"(поріг {threshold:.2f}) -> {result}"
    )
    return result

def detect_wake_word():
    # Виявлення ключового слова активації та повернення аудіосигналу.
    audio_signal = detect_wake_word_stream(
        chunk_duration=0.25,
        window_duration=2.0,
        sr=16000
    )

    if audio_signal is not None:
        return True, audio_signal
    return False, None


def transcribe_audio_google(return_audio=False):
    """Розпізнає команду; повертає також аудіо для ідентифікації мовця."""
    QtCore.QThread.msleep(300)

    recognizer = sr.Recognizer()

    # Дозволяємо природні паузи між словами
    recognizer.pause_threshold = 1.5

    # Зберігаємо трохи тиші на початку та наприкінці
    recognizer.non_speaking_duration = 0.7

    # Не ігноруємо короткі голосові команди
    recognizer.phrase_threshold = 0.2

    # Автоматичне пристосування до шуму
    recognizer.dynamic_energy_threshold = True

    with sr.Microphone() as source:
        print("🎙 Слухаю команду")
        try:
            audio = recognizer.listen(source, timeout=14, phrase_time_limit=19)
            text = recognizer.recognize_google(audio, language="uk-UA").lower()
            print("🔎 Розпізнано текст:", text)
            if return_audio:
                raw = np.frombuffer(audio.get_raw_data(convert_rate=16000, convert_width=2), dtype=np.int16)
                audio_np = raw.astype(np.float32) / 32768.0
                return text, audio_np
            return text
        except Exception as e:
            print(f"⚠️ Не вдалося розпізнати команду: {e}")
            return ("", None) if return_audio else ""


def execute_command_pipeline(original_text, speaker_name="Гість", session_id=None,
                             trigger_type="wake_word", command_audio=None):
    """Єдина точка виконання голосової команди та її запису в БД."""
    started = time.perf_counter()
    original_text = (original_text or "").strip()
    if not original_text:
        return {"success": False, "status": "not_recognized", "intent": None, "room": None,
                "speaker": speaker_name, "command_id": None}

    verified_speaker = speaker_name or "Гість"
    verification_stage = "wake_word"
    if command_audio is not None and len(command_audio) > 0:
        command_speaker = identify_speaker_from_audio(command_audio)
        if command_speaker != "Гість":
            verified_speaker = command_speaker
            verification_stage = "command_audio"
        else:
            verification_stage = "command_audio_unknown_fallback_wake"

    lem = lemmatize_text(original_text)
    intent, conf, source = classify_intent(lem)
    if "вентилятор" in lem or "пропелер" in lem:
        if any(x in lem for x in ("вимк", "викл", "зупин")):
            intent, conf, source = "Вимкнення кондиціонера", 1.0, "AC explicit phrase"
        elif any(x in lem for x in ("увімк", "включ", "вкл", "запуст")):
            intent, conf, source = "Увімкнення кондиціонера", 1.0, "AC explicit phrase"
    if "телевіз" in lem or "екран" in lem:
        if any(x in lem for x in ("вимк", "викл", "зупин")):
            intent, conf, source = "Вимкнення телевізора", 1.0, "TV explicit phrase"
        elif any(x in lem for x in ("увімк", "включ", "вкл", "запуст")):
            intent, conf, source = "Увімкнення телевізора", 1.0, "TV explicit phrase"
    requested_room = extract_room(lem)
    if requested_room == "Невідомо":
        requested_room = None

    # Пристрій визначається безпосередньо з тексту команди,
    # щоб запобігти виконанню неоднозначних дій.
    device_name = None
    intent_l = (intent or "").lower()
    for full_name, stem in DEVICE_FORMS.items():
        if stem in lem:
            device_name = full_name
            break
    if "пропелер" in lem:
        device_name = "Кондиціонер"
    if "вентилятор" in lem:
        device_name = "Кондиціонер"
    if "екран" in lem:
        device_name = "Телевізор"

    if intent == "unknown" or device_name is None:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        command_id = log_command(
            session_id=session_id, speaker_name=verified_speaker, raw_text=original_text,
            normalized_text=lem, intent=intent, confidence=conf,
            classification_source=source, room_name=requested_room, device_name=None,
            requested_action=None, execution_status="rejected",
            execution_result=None, error_message="Не вдалося однозначно визначити пристрій",
            response_time_ms=elapsed_ms, trigger_type=trigger_type, initiated_by="user",
            speaker_verification_stage=verification_stage
        )
        return {"success": False, "status": "rejected", "command_id": command_id,
                "speaker": verified_speaker, "verification_stage": verification_stage,
                "intent": intent, "confidence": conf, "room": requested_room,
                "device": None, "error": "Не вдалося однозначно визначити пристрій"}

    # Визначення пристрою відповідно до конфігурації розумного будинку.
    device = resolve_device(device_name, requested_room)
    if device is None:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        reason = ("Пристрій відсутній у вказаній кімнаті" if requested_room
                  else "Кімната не вказана, а пристрій неоднозначний")
        command_id = log_command(
            session_id=session_id, speaker_name=verified_speaker, raw_text=original_text,
            normalized_text=lem, intent=intent, confidence=conf,
            classification_source=source, room_name=requested_room, device_name=None,
            requested_action=intent.split(" ", 1)[0] if intent else None,
            execution_status="rejected", execution_result=None, error_message=reason,
            response_time_ms=elapsed_ms, trigger_type=trigger_type, initiated_by="user",
            speaker_verification_stage=verification_stage
        )
        return {"success": False, "status": "rejected", "command_id": command_id,
                "speaker": verified_speaker, "verification_stage": verification_stage,
                "intent": intent, "confidence": conf, "room": requested_room,
                "device": None, "error": reason}

    actual_room = device.room.name
    requested_action = intent.split(" ", 1)[0] if intent else None

    if is_physical_device(device.name, actual_room) and command_audio is not None and (
        verification_stage != "command_audio" or verified_speaker != speaker_name
    ):
        reason = "Спікер команди не збігається зі спікером ключового слова або не розпізнаний"
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        command_id = log_command(
            session_id=session_id, speaker_name=verified_speaker, raw_text=original_text,
            normalized_text=lem, intent=intent, confidence=conf,
            classification_source=source, room_name=actual_room, device_name=device.name,
            requested_action=requested_action, execution_status="rejected",
            execution_result=None, error_message=reason, response_time_ms=elapsed_ms,
            trigger_type=trigger_type, initiated_by="user", speaker_verification_stage=verification_stage)
        return {"success": False, "status": "rejected", "command_id": command_id,
                "speaker": verified_speaker, "device": device.name, "error": reason}

    # Визначення цільового стану пристрою та запобігання повторному виконанню дії.
    if any(x in intent_l for x in ["відкрит", "відчин"]):
        target_state = "open"
    elif any(x in intent_l for x in ["закрит", "зачин"]):
        target_state = "closed"
    elif any(x in intent_l for x in ["увімк", "включ", "вкл", "запуск", "запуст"]):
        target_state = "on"
    elif any(x in intent_l for x in ["вимк", "викл", "зупин"]):
        target_state = "off"
    else:
        target_state = None

    current_state = get_latest_device_state_by_id(device.id)
    if (target_state is not None and current_state == target_state
            and not is_physical_device(device.name, actual_room)):
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        already_message = "Пристрій уже у потрібному стані; повторну дію пропущено."
        command_id = log_command(
            session_id=session_id, speaker_name=verified_speaker, raw_text=original_text,
            normalized_text=lem, intent=intent, confidence=conf,
            classification_source=source, room_name=actual_room, device_name=device.name,
            requested_action=requested_action, execution_status="already_in_state",
            execution_result=already_message, error_message=None,
            response_time_ms=elapsed_ms, trigger_type=trigger_type, initiated_by="user",
            speaker_verification_stage=verification_stage
        )
        print(f"ℹ️ {device.name} у кімнаті {actual_room} уже має стан '{target_state}'. Дію пропущено.")
        return {
            "success": True, "status": "already_in_state", "command_id": command_id,
            "speaker": verified_speaker, "verification_stage": verification_stage,
            "intent": intent, "confidence": conf, "room": actual_room,
            "device": device.name, "action": requested_action, "error": None,
            "result": already_message
        }

    result = process_intent(intent, actual_room, resolved_device=device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    status = result.get("status", "executed")
    requested_action = result.get("action") or requested_action
    execution_result = result.get("result")
    error_message = result.get("error")

    command_id = log_command(
        session_id=session_id, speaker_name=verified_speaker, raw_text=original_text,
        normalized_text=lem, intent=intent, confidence=conf,
        classification_source=source, room_name=actual_room, device_name=device.name,
        requested_action=requested_action, execution_status=status,
        execution_result=execution_result, error_message=error_message,
        response_time_ms=elapsed_ms, trigger_type=trigger_type, initiated_by="user",
        speaker_verification_stage=verification_stage
    )

    if status in {"executed", "success"}:
        if target_state is not None:
            state = target_state
        else:
            state = "active"
        log_device_state(device.name, actual_room, state, command_id=command_id,
                         source="assistant", changed_by=verified_speaker)

    return {
        "success": status in {"executed", "success", "already_in_state"}, "status": status,
        "command_id": command_id, "speaker": verified_speaker,
        "verification_stage": verification_stage, "intent": intent,
        "confidence": conf, "room": actual_room, "device": device.name,
        "action": requested_action, "error": error_message,
        "result": execution_result
    }

def execute_manual_device_action(device_name, room_name, state, speaker_name=None):
    device = resolve_device(device_name, room_name)
    if device is None or device.room.name != room_name:
        return {"success": False, "status": "rejected", "error": "Пристрій не знайдено у цій кімнаті"}

    # Запобігання повторному виконанню дії для віртуального пристрою.
    if (get_latest_device_state_by_id(device.id) == state
            and not is_physical_device(device_name, room_name)):
        logged = log_manual_device_action(device_name, room_name, state, speaker_name)
        return {"success": True, "status": "already_in_state", "device": device_name,
                "room": room_name, "command_id": logged.get("command_id")}

    if device_name in {"Штори", "Двері", "Вікно"}:
        action = "Відкриття" if state == "open" else "Закриття"
    else:
        action = "Увімкнення" if state == "on" else "Вимкнення"
    intent = f"{action} {device_name}"
    result = process_intent(intent, room_name, resolved_device=device)
    if result.get("status") not in {"executed", "success", "already_in_state"}:
        return {"success": False, "status": result.get("status"), "error": result.get("error")}

    logged = log_manual_device_action(device_name, room_name, state, speaker_name)
    return {"success": True, "status": logged.get("status", "executed"), "device": device_name,
            "room": room_name, "command_id": logged.get("command_id")}

def process_intent(intent, room, resolved_device=None):
    print(f"🔧 Виконую дію: {intent} у кімнаті {room}")
    intent_l = (intent or "").lower()
    device_found = resolved_device.name if resolved_device is not None else None

    action = intent.split(" ", 1)[0] if intent else "unknown"
    if device_found is None:
        return {"status": "rejected", "device": None, "action": action,
                "result": None, "error": "Пристрій не визначено"}

    # Фізичні пристрої керуються через Home Assistant,
    # для інших пристроїв використовується програмна симуляція.
    if is_physical_device(device_found, room):
        executor = (execute_ac_action if device_found == "Кондиціонер" else
                    execute_tv_action if device_found == "Телевізор" else execute_light_action)
        if any(x in intent_l for x in ("вимк", "викл", "зупин")):
            return executor(False)
        if any(x in intent_l for x in ("увімк", "включ", "вкл", "запуст")):
            return executor(True)
        return {"status": "rejected", "device": device_found, "action": action,
                "result": None, "error": "Неоднозначна дія з пристроєм"}
    result_text = "Команда прийнята"

    try:
        if device_found:
            stem = DEVICE_FORMS[device_found]
            sound_info = SIMULATED_SOUNDS.get(stem)
            sound_path = None
            if isinstance(sound_info, dict):
                if any(w in intent_l for w in ["відкрит", "відчин"]):
                    sound_path = sound_info.get("open")
                elif any(w in intent_l for w in ["закрит", "зачин"]):
                    sound_path = sound_info.get("close")
            elif "увімк" in intent_l and sound_info:
                sound_path = sound_info

            if sound_path:
                print(f"🔊 Відтворюю звук: {sound_path}")
                play_sound_qt(sound_path)
                result_text = "Симуляцію виконано"
            else:
                result_text = "Команда виконана або передана пристрою"

        print("✅ Команда виконана")
        return {"status": "executed", "device": device_found, "action": action,
                "result": result_text, "error": None}
    except Exception as e:
        print(f"❌ Помилка виконання: {e}")
        return {"status": "failed", "device": device_found, "action": action,
                "result": None, "error": str(e)}

