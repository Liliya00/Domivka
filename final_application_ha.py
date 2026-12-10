# Графічний інтерфейс інформаційної системи «Домівка».

import sys
import os

from PyQt5 import QtWidgets, QtCore
from PyQt5.QtCore import Qt, QObject, QPointF, QSize, QUrl
from PyQt5.QtGui import QPainter, QColor, QFont, QPaintEvent
from PyQt5.QtWidgets import QAbstractButton
from PyQt5.QtMultimedia import QSoundEffect

from final_voice_assistant_full_pipeline_ha import (
    transcribe_audio_google,
    identify_speaker_from_audio,
    detect_wake_word,
    execute_command_pipeline,
    execute_manual_device_action
)

from database import start_session, finish_session, get_latest_device_states, get_recent_commands

ROOMS = ["🛋 Вітальня", "🍳 Кухня", "🛏 Спальня", "🛁 Ванна"]

ROOM_DEVICES = {
    "Вітальня": ["Світло", "Телевізор", "Штори", "Робот-пилосос", "Кондиціонер", "Двері", "Вікно", "Музика"],
    "Кухня": ["Світло", "Телевізор", "Штори", "Робот-пилосос", "Кондиціонер", "Двері", "Вікно", "Музика", "Посудомийна машина"],
    "Спальня": ["Світло", "Телевізор", "Штори", "Робот-пилосос", "Кондиціонер", "Двері", "Вікно", "Музика"],
    "Ванна": ["Світло", "Робот-пилосос", "Двері", "Музика", "Пральна машина", "Бойлер"]
}

DEVICE_EMOJI = {
    "Світло": "💡", "Телевізор": "🖥️", "Штори": "🪟", "Робот-пилосос": "🧹",
    "Кондиціонер": "💨", "Двері": "🚪", "Вікно": "🖼️", "Музика": "🎵",
    "Посудомийна машина": "🍴", "Пральна машина": "🧺", "Бойлер": "🚿"
}

DEVICE_FORMS = {
    "Світло": "світло", "Телевізор": "телевізора", "Штори": "штори",
    "Робот-пилосос": "робота-пилососа", "Кондиціонер": "кондиціонера", "Двері": "двері",
    "Вікно": "вікна", "Музика": "музику", "Посудомийна машина": "посудомийну машину",
    "Пральна машина": "пральну машину", "Бойлер": "бойлер"
}

INTENT_DEVICE_MAP = {
    "світла": "Світло", "телевізора": "Телевізор", "кондиціонера": "Кондиціонер",
    "штор": "Штори", "дверей": "Двері", "вікна": "Вікно", "музики": "Музика",
    "робота-пилососа": "Робот-пилосос", "пральної машини": "Пральна машина",
    "посудомийної машини": "Посудомийна машина", "бойлера": "Бойлер"
}

LOCATION_FORMS = {
    "Вітальня": "у вітальні", "Кухня": "на кухні",
    "Спальня": "у спальні", "Ванна": "у ванній"
}

DEVICE_ACTIONS = {
    "default": ("Увімкнено", "Вимкнено", "увімкнено", "вимкнено"),
    "Штори": ("Відкрито", "Закрито", "відкрито", "закрито"),
    "Двері": ("Відчинено", "Зачинено", "відчинено", "зачинено"),
    "Вікно": ("Відчинено", "Зачинено", "відчинено", "зачинено")
}

# Графічне відображення перемикача стану пристрою.
class SwitchPrivate(QObject):
    def __init__(self, q, parent=None):
        super().__init__(parent)
        self.mPointer = q

    def draw(self, painter):
        r = self.mPointer.rect()
        margin = int(r.height() * 0.1)
        painter.setRenderHint(QPainter.Antialiasing)

        if self.mPointer.isChecked():
            painter.setBrush(QColor("#80deea"))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(r, r.height()/2, r.height()/2)
            x = r.height()/2 + (r.width() - r.height())
            radius = r.height()/2 - margin
            painter.setBrush(QColor("#ffffff"))
            painter.drawEllipse(QPointF(x, r.height()/2), radius, radius)
        else:
            painter.setBrush(QColor("#cccccc"))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(r, r.height()/2, r.height()/2)
            radius = r.height()/2 - margin
            painter.setBrush(QColor("#eeeeee"))
            painter.drawEllipse(QPointF(r.height()/2, r.height()/2), radius, radius)

    def animate(self, checked):
        self.mPointer.update()

class ToggleSwitch(QAbstractButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.dPtr = SwitchPrivate(self)
        self.setCheckable(True)
        self.clicked.connect(self.dPtr.animate)

    def sizeHint(self):
        return QSize(50, 25)

    def paintEvent(self, event: QPaintEvent):
        painter = QPainter(self)
        self.dPtr.draw(painter)

class DeviceCard(QtWidgets.QFrame):
    def __init__(self, name, parent_window, room_name):
        super().__init__()
        self.parent_window = parent_window
        self.device_name = name
        self.room_name = room_name

        self.setFixedSize(170, 170)
        self.setStyleSheet('QFrame { background-color: #fff7e6; border-radius: 20px; }')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)

        emoji = QtWidgets.QLabel(DEVICE_EMOJI.get(name, "🔌"))
        emoji.setFont(QFont("Arial", 40))
        emoji.setAlignment(Qt.AlignCenter)

        label = QtWidgets.QLabel(name)
        label.setFont(QFont("Arial", 18))
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignCenter)
        label.setFixedHeight(50)

        toggle_row = QtWidgets.QHBoxLayout()
        actions = DEVICE_ACTIONS.get(name, DEVICE_ACTIONS["default"])
        self.state_text = QtWidgets.QLabel(actions[1])
        self.state_text.setFont(QFont("Arial", 17))
        self.state_text.setAlignment(Qt.AlignLeft)

        self.toggle = ToggleSwitch()
        self.toggle.toggled.connect(self.on_toggle)

        toggle_row.addWidget(self.state_text)
        toggle_row.addStretch()
        toggle_row.addWidget(self.toggle)

        layout.addWidget(emoji)
        layout.addWidget(label)
        layout.addLayout(toggle_row)

    def update_state(self, state):
        actions = DEVICE_ACTIONS.get(self.device_name, DEVICE_ACTIONS["default"])
        history_label = actions[2] if state else actions[3]
        self.state_text.setText(history_label)

    def set_state_programmatically(self, state, suppress_history=False):
        self.toggle.blockSignals(True)
        self.toggle.setChecked(state)
        self.toggle.blockSignals(False)

        self.update_state(state)

        if not suppress_history and self.parent_window:
            intent = f"{'Увімкнення' if state else 'Вимкнення'} {self.device_name}"
            self.parent_window.add_history_entry(intent, self.room_name)

    def on_toggle(self, state):
        target_state = ("open" if state else "closed") if self.device_name in ["Штори", "Двері", "Вікно"] else ("on" if state else "off")
        result = execute_manual_device_action(
            self.device_name, self.room_name, target_state, None
        )
        if result.get("success"):
            self.update_state(state)
            if self.parent_window:
                intent_action = "Відкриття" if self.device_name in ["Штори", "Двері", "Вікно"] and state else \
                                "Закриття" if self.device_name in ["Штори", "Двері", "Вікно"] else \
                                ("Увімкнення" if state else "Вимкнення")
                self.parent_window.add_history_entry(
                    f"{intent_action} {self.device_name}", self.room_name, "GUI"
                )
        else:
            self.toggle.blockSignals(True)
            self.toggle.setChecked(not state)
            self.toggle.blockSignals(False)

class RoomTab(QtWidgets.QWidget):
    def __init__(self, room_name, parent_window):
        super().__init__()
        layout = QtWidgets.QVBoxLayout()
        title_container = QtWidgets.QFrame()
        title_container.setStyleSheet("background-color: #e1f5fe; border-radius: 10px;")
        title_layout = QtWidgets.QHBoxLayout(title_container)

        title = QtWidgets.QLabel(f"Налаштування для кімнати: {room_name}")
        title.setFont(QFont("Arial", 18))
        title.setAlignment(Qt.AlignCenter)

        title_layout.addWidget(title)
        layout.addWidget(title_container)

        grid = QtWidgets.QGridLayout()
        grid.setSpacing(20)
        room_key = room_name.split(" ")[1] if " " in room_name else room_name

        for i, dev in enumerate(ROOM_DEVICES.get(room_key, [])):
            card = DeviceCard(dev, parent_window, room_key)
            grid.addWidget(card, i // 3, i % 3)

        layout.addLayout(grid)
        layout.addStretch()
        self.setLayout(layout)

class MicCircleButton(QtWidgets.QPushButton):
    def __init__(self):
        super().__init__("🎤")
        self.setFixedSize(90, 90)
        self.setStyleSheet('''
            QPushButton { border: none; border-radius: 45px; background-color: #80deea; font-size: 45px; }
            QPushButton:hover { background-color: #4dd0e1; }
        ''')

class SideTab(QtWidgets.QPushButton):
    def __init__(self, text, count=0, selected=False):
        super().__init__(f"{text} ({count})")
        self.setFont(QFont("Arial", 19, QFont.Bold if selected else QFont.Normal))
        self.setStyleSheet(f'''
            QPushButton {{
                text-align: left; padding: 10px; border: none; border-radius: 8px;
                background-color: {'#b2ebf2' if selected else '#e0f7fa'};
                font-weight: {'bold' if selected else 'normal'};
            }}
            QPushButton:hover {{ background-color: #b2ebf2; }}
        ''')

# Фонове виявлення ключового слова активації.
class WakeWordThread(QtCore.QThread):
    wake_detected = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.running = True
        self.paused = False

    def run(self):
        while self.running:
            if not self.paused:
                is_wake, audio = detect_wake_word()

                if is_wake:
                    self.paused = True
                    self.wake_detected.emit(audio)
                    self.msleep(200)
            else:
                self.msleep(50)

    def stop(self): self.running = False
    def pause(self): self.paused = True
    def resume(self): self.paused = False

# Запис і розпізнавання голосової команди в окремому потоці.
class ListeningThread(QtCore.QThread):
    result_ready = QtCore.pyqtSignal(object)
    error_occurred = QtCore.pyqtSignal(str)

    def run(self):
        try:
            text, audio = transcribe_audio_google(return_audio=True)
            self.result_ready.emit((text, audio))
        except Exception as e:
            self.error_occurred.emit(str(e))

class SmartHomeApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Розумний будинок із голосовим помічником")
        self.resize(1200, 700)

        self.activation_effect = QSoundEffect(self)
        path = os.path.abspath("activation.wav")
        if os.path.exists(path):
            self.activation_effect.setSource(QUrl.fromLocalFile(path))
            self.activation_effect.setVolume(0.9)

        central = QtWidgets.QWidget()
        main_layout = QtWidgets.QHBoxLayout(central)
        self.setCentralWidget(central)

        side_panel = QtWidgets.QVBoxLayout()
        voice_section = QtWidgets.QVBoxLayout()
        self.voice_btn = MicCircleButton()
        self.voice_btn.clicked.connect(lambda: self.activate_assistant(None))
        voice_section.addWidget(self.voice_btn, alignment=Qt.AlignHCenter)

        self.status_label = QtWidgets.QLabel("🔎 Виявляю ключове слово…")
        self.status_label.setFont(QFont("Arial", 16))
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setFixedWidth(225)
        voice_section.addWidget(self.status_label)
        voice_section.addSpacing(10)
        side_panel.addLayout(voice_section)

        self.room_buttons = []

        for i, room in enumerate(ROOMS):
            room_key = room.split(" ")[1] if " " in room else room
            count = len(ROOM_DEVICES.get(room_key, []))

            btn = SideTab(room, count, selected=(i == 0))
            btn.clicked.connect(
                lambda checked, idx=i: self.switch_room(idx)
            )

            self.room_buttons.append(btn)
            side_panel.addWidget(btn)

        side_panel.addStretch()
        main_layout.addLayout(side_panel, 1)

        self.stack = QtWidgets.QStackedWidget()
        for room in ROOMS:
            self.stack.addWidget(RoomTab(room, self))
        main_layout.addWidget(self.stack, 4)

        self.history_panel = QtWidgets.QVBoxLayout()
        history_label = QtWidgets.QLabel("🕘 Історія команд")
        history_label.setFont(QFont("Arial", 18))
        history_label.setAlignment(Qt.AlignCenter)

        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setStyleSheet("background-color: #fff7e6; border-radius: 20px;")

        history_container = QtWidgets.QWidget()
        self.history_layout = QtWidgets.QVBoxLayout(history_container)
        self.history_layout.addStretch(1)

        self.scroll_area.setWidget(history_container)
        self.history_panel.addWidget(history_label)
        self.history_panel.addWidget(self.scroll_area)
        main_layout.addLayout(self.history_panel, 3)

        self.wake_thread = WakeWordThread()
        self.wake_thread.wake_detected.connect(self.activate_assistant)
        self.wake_thread.start()
        self.is_listening = False

        self.last_intent = None
        self.last_room = None
        self.last_command_success = False
        self.current_speaker = "Гість"
        self.current_session_id = None

        self.restore_persistent_state()
        self.load_persistent_history()

    def restore_persistent_state(self):
        states = get_latest_device_states()
        for room_name, devices in states.items():
            for device_name, state in devices.items():
                if state is None:
                    continue
                is_on = state in {"on", "open", "active"}
                self.update_toggle(room_name, device_name, is_on)

    def load_persistent_history(self):
        rows = list(reversed(get_recent_commands(50)))
        for row in rows:
            if row.get("status") in {"executed", "success"} and row.get("intent") and row.get("room"):
                self.add_history_entry(row["intent"], row["room"], row.get("speaker", "Гість"))

    def play_activation_sound(self):
        if self.activation_effect.source().isValid():
            self.activation_effect.play()
            while self.activation_effect.isPlaying():
                QtCore.QCoreApplication.processEvents()

    def activate_assistant(self, audio_signal=None):
        if self.is_listening:
            return
        self.is_listening = True
        self.wake_thread.pause()

        if audio_signal is not None:
            self.current_speaker = identify_speaker_from_audio(audio_signal)
            print(f"👤 Розпізнаний мовець: {self.current_speaker}")
            self.current_session_id = start_session(self.current_speaker, "wake_word")
        else:
            self.current_speaker = "Локальний користувач"
            self.current_session_id = start_session(self.current_speaker, "gui")

        self.play_activation_sound()
        QtCore.QThread.msleep(200)

        self.status_label.setText("🎧 Слухаю команду…")
        QtCore.QCoreApplication.processEvents()

        if hasattr(self, 'listening_thread') and self.listening_thread.isRunning():
            return

        self.listening_thread = ListeningThread()
        self.listening_thread.result_ready.connect(self.process_transcription)
        self.listening_thread.error_occurred.connect(self.handle_transcription_error)
        self.listening_thread.finished.connect(self.reset_listening_state)
        self.listening_thread.start()

    def reset_listening_state(self):
        if self.last_command_success and self.last_intent and self.last_room:
            parts = self.last_intent.split()
            action = parts[0] if parts else ""
            device_raw = " ".join(parts[1:]) if len(parts) > 1 else ""

            device_key = device_raw.lower().strip()
            normalized_device = INTENT_DEVICE_MAP.get(device_key, device_raw.strip().capitalize())

            is_on = action in ["Увімкнення", "Відкриття", "Відчинення"]
            self.update_toggle(self.last_room, normalized_device, is_on)

        self.last_intent = None
        self.last_room = None
        self.last_command_success = False
        if self.current_session_id is not None:
            finish_session(self.current_session_id)
        self.current_session_id = None
        self.current_speaker = "Гість"
        self.is_listening = False
        self.wake_thread.resume()

    def process_transcription(self, payload):
        original, command_audio = payload
        if not original.strip():
            self.status_label.setText("❗ Команда не розпізнана!")
            QtCore.QTimer.singleShot(4000, lambda: self.status_label.setText("🔎 Виявляю ключове слово…"))
            return

        result = execute_command_pipeline(
            original_text=original,
            speaker_name=self.current_speaker,
            session_id=self.current_session_id,
            trigger_type="wake_word",
            command_audio=command_audio
        )

        self.current_speaker = result.get("speaker", self.current_speaker)
        self.last_intent = result.get("intent")
        self.last_room = result.get("room")
        self.last_command_success = bool(result.get("success"))

        if result.get("success"):
            self.status_label.setText("✅ Команда виконана!")
            if result.get("device") and result.get("room"):
                intended = (result.get("intent") or "").lower()
                if any(key in intended for key in ("вимк", "викл", "зупин")):
                    self.update_toggle(result["room"], result["device"], False)
                elif any(key in intended for key in ("увімк", "включ", "запуст")):
                    self.update_toggle(result["room"], result["device"], True)
            self.add_history_entry(
                result.get("intent", "Команда"),
                result.get("room", "Вітальня"),
                result.get("speaker", self.current_speaker)
            )
        else:
            self.status_label.setText("Команду не вдалося виконати")

        QtCore.QTimer.singleShot(4000, lambda: self.status_label.setText("🔎 Виявляю ключове слово…"))

    def handle_transcription_error(self, msg):
        print(f"Помилка запису або розпізнавання аудіо: {msg}")
        self.status_label.setText("Не вдалося розпізнати мову.")
        QtCore.QTimer.singleShot(4000, lambda: self.status_label.setText("🔎 Виявляю ключове слово…"))

    def switch_room(self, index):
        for i, btn in enumerate(self.room_buttons):
            selected = (i == index)
            btn.setFont(QFont("Arial", 19, QFont.Bold if selected else QFont.Normal))
            btn.setStyleSheet(f'''
                QPushButton {{
                    text-align: left; padding: 10px; border: none; border-radius: 8px;
                    background-color: {'#b2ebf2' if selected else '#e0f7fa'};
                    font-weight: {'bold' if selected else 'normal'};
                }}
                QPushButton:hover {{ background-color: #b2ebf2; }}
            ''')
        self.stack.setCurrentIndex(index)

    def add_history_entry(self, intent: str, room: str, speaker=None):
        if speaker is None:
            speaker = self.current_speaker
        positive_intents = ["Увімкнення", "Відкриття", "Відчинення"]
        negative_intents = ["Вимкнення", "Закриття", "Зачинення"]

        bullet = "🟢" if any(intent.startswith(p) for p in positive_intents) else \
            "🔴" if any(intent.startswith(n) for n in negative_intents) else "⚪"

        parts = intent.split()
        action = parts[0] if parts else intent
        device = " ".join(parts[1:]) if len(parts) > 1 else ""

        device_form = DEVICE_FORMS.get(device, device)
        location_form = LOCATION_FORMS.get(room, f"у {room.lower()}")

        text = f"{action} {device_form} {location_form}"
        label = QtWidgets.QLabel(f"{bullet} {text}  ·  👤 {speaker}")
        label.setFont(QFont("Arial", 16))
        label.setWordWrap(True)
        label.setStyleSheet("margin-bottom: 8px;")
        self.history_layout.insertWidget(self.history_layout.count() - 1, label)

        if self.history_layout.count() > 61:
            old = self.history_layout.itemAt(0).widget()
            if old:
                old.setParent(None)

        QtCore.QTimer.singleShot(0, lambda: self.scroll_area.verticalScrollBar().setValue(
            self.scroll_area.verticalScrollBar().maximum()))

    def update_toggle(self, room_name, device_name, state: bool):
        # Оновлення стану пристрою в інтерфейсі без повторного виконання команди.
        target_room = room_name.strip().lower()
        target_device = device_name.strip().lower()

        for card in self.findChildren(DeviceCard):
            if (card.room_name.strip().lower() == target_room
                    and card.device_name.strip().lower() == target_device):
                card.set_state_programmatically(state, suppress_history=True)
                return True
        print(f"Картку пристрою не знайдено: {room_name} / {device_name}")
        return False

    def closeEvent(self, event):
        if hasattr(self, "wake_thread"):
            self.wake_thread.running = False
            self.wake_thread.quit()
            self.wake_thread.wait()

        event.accept()

if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    window = SmartHomeApp()
    window.show()
    sys.exit(app.exec_())
