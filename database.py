#Модуль роботи з базою даних інформаційної системи «Домівка».

import os
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine,
    select
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker, joinedload

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "domivko.db")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def utc_now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Speaker(Base):
    __tablename__ = "speakers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    role: Mapped[str] = mapped_column(String(30), default="user")
    is_guest: Mapped[bool] = mapped_column(Boolean, default=False)
    profile_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    last_seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    sessions = relationship("Session", back_populates="speaker")
    commands = relationship("Command", back_populates="speaker")


class Room(Base):
    __tablename__ = "rooms"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    devices = relationship("Device", back_populates="room")
    commands = relationship("Command", back_populates="room")


class Device(Base):
    __tablename__ = "devices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    device_type: Mapped[str] = mapped_column(String(50), nullable=False)
    room_id: Mapped[int] = mapped_column(ForeignKey("rooms.id"), nullable=False)
    ha_entity_id: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    room = relationship("Room", back_populates="devices")
    commands = relationship("Command", back_populates="device")
    state_history = relationship("DeviceStateHistory", back_populates="device")


class Session(Base):
    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_uuid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    speaker_id: Mapped[Optional[int]] = mapped_column(ForeignKey("speakers.id"), nullable=True)
    trigger_type: Mapped[str] = mapped_column(String(30), default="wake_word")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    speaker = relationship("Speaker", back_populates="sessions")
    commands = relationship("Command", back_populates="session")


class Command(Base):
    __tablename__ = "commands"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[Optional[int]] = mapped_column(ForeignKey("sessions.id"), nullable=True)
    speaker_id: Mapped[Optional[int]] = mapped_column(ForeignKey("speakers.id"), nullable=True)
    room_id: Mapped[Optional[int]] = mapped_column(ForeignKey("rooms.id"), nullable=True)
    device_id: Mapped[Optional[int]] = mapped_column(ForeignKey("devices.id"), nullable=True)

    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    intent: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    intent_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    classification_source: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)

    requested_action: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    trigger_type: Mapped[str] = mapped_column(String(30), default="wake_word")
    initiated_by: Mapped[str] = mapped_column(String(30), default="user")

    execution_status: Mapped[str] = mapped_column(String(30), default="received")
    execution_result: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    response_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    speaker_verification_stage: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    executed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    session = relationship("Session", back_populates="commands")
    speaker = relationship("Speaker", back_populates="commands")
    room = relationship("Room", back_populates="commands")
    device = relationship("Device", back_populates="commands")
    predictions = relationship("Prediction", back_populates="command")


class DeviceStateHistory(Base):
    __tablename__ = "device_state_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    device_id: Mapped[int] = mapped_column(ForeignKey("devices.id"), nullable=False)
    command_id: Mapped[Optional[int]] = mapped_column(ForeignKey("commands.id"), nullable=True)
    old_state: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    new_state: Mapped[str] = mapped_column(String(100), nullable=False)
    changed_by: Mapped[str] = mapped_column(String(30), default="user")
    source: Mapped[str] = mapped_column(String(30), default="assistant")
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    device = relationship("Device", back_populates="state_history")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    command_id: Mapped[Optional[int]] = mapped_column(ForeignKey("commands.id"), nullable=True)
    speaker_id: Mapped[Optional[int]] = mapped_column(ForeignKey("speakers.id"), nullable=True)
    predicted_intent: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    predicted_device: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    predicted_room: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    probability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    was_confirmed: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    command = relationship("Command", back_populates="predictions")


class LearningEvent(Base):
    __tablename__ = "learning_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    speaker_id: Mapped[Optional[int]] = mapped_column(ForeignKey("speakers.id"), nullable=True)
    command_id: Mapped[Optional[int]] = mapped_column(ForeignKey("commands.id"), nullable=True)
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    old_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    new_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


def init_db():
    Base.metadata.create_all(engine)
    seed_base_data()


def seed_base_data():
    rooms = ["Вітальня", "Кухня", "Спальня", "Ванна"]
    room_devices = {
        "Вітальня": ["Світло", "Телевізор", "Штори", "Робот-пилосос", "Кондиціонер", "Двері", "Вікно", "Музика"],
        "Кухня": ["Світло", "Телевізор", "Штори", "Робот-пилосос", "Кондиціонер", "Двері", "Вікно", "Музика", "Посудомийна машина"],
        "Спальня": ["Світло", "Телевізор", "Штори", "Робот-пилосос", "Кондиціонер", "Двері", "Вікно", "Музика"],
        "Ванна": ["Світло", "Робот-пилосос", "Двері", "Музика", "Пральна машина", "Бойлер"],
    }

    with SessionLocal() as db:
        room_map = {}
        for room_name in rooms:
            room = db.scalar(select(Room).where(Room.name == room_name))
            if room is None:
                room = Room(name=room_name)
                db.add(room)
                db.flush()
            room_map[room_name] = room

        # Оновлення активності пристроїв зі збереженням історичних записів.
        for device_name in {d for values in room_devices.values() for d in values}:
            expected_rooms = {r for r, values in room_devices.items() if device_name in values}
            devices = db.scalars(select(Device).where(Device.name == device_name)).all()

            for d in devices:
                if d.room and d.room.name not in expected_rooms:
                    d.is_active = False
                elif d.room and d.room.name in expected_rooms:
                    d.is_active = True

        db.flush()
        for room_name, names in room_devices.items():
            room = room_map[room_name]
            for device_name in names:
                exists = db.scalar(select(Device).where(
                    Device.name == device_name, Device.room_id == room.id
                ))
                if exists is None:
                    db.add(Device(name=device_name, device_type=device_name, room_id=room.id))
        db.commit()


def get_devices(device_name: str, room_name: Optional[str] = None):
    with SessionLocal() as db:
        stmt = select(Device).where(Device.name == device_name, Device.is_active.is_(True))
        if room_name:
            room = _find_room(db, room_name)
            if room is None:
                return []
            stmt = stmt.where(Device.room_id == room.id)
        return db.scalars(stmt).all()


def resolve_device(device_name: str, requested_room: Optional[str]):
    with SessionLocal() as db:
        if requested_room and requested_room != "Невідомо":
            room = _find_room(db, requested_room)
            if room is None:
                return None
            return db.scalar(select(Device).options(joinedload(Device.room)).where(
                Device.name == device_name, Device.room_id == room.id, Device.is_active.is_(True)
            ))

        # Якщо кімнату не зазначено, пріоритет надається вітальні.
        living = _find_room(db, "Вітальня")
        if living:
            device = db.scalar(select(Device).options(joinedload(Device.room)).where(
                Device.name == device_name, Device.room_id == living.id, Device.is_active.is_(True)
            ))
            if device:
                return device

        devices = db.scalars(select(Device).options(joinedload(Device.room)).where(
            Device.name == device_name, Device.is_active.is_(True)
        )).all()
        return devices[0] if len(devices) == 1 else None


def get_latest_device_state(device_name: str, room_name: str):
    with SessionLocal() as db:
        room = _find_room(db, room_name)
        if room is None:
            return None
        device = db.scalar(select(Device).where(Device.name == device_name, Device.room_id == room.id))
        if device is None:
            return None
        row = db.scalar(select(DeviceStateHistory).where(
            DeviceStateHistory.device_id == device.id
        ).order_by(DeviceStateHistory.changed_at.desc()))
        return row.new_state if row else None


def get_latest_device_state_by_id(device_id: int):
    with SessionLocal() as db:
        row = db.scalar(
            select(DeviceStateHistory)
            .where(DeviceStateHistory.device_id == device_id)
            .order_by(DeviceStateHistory.changed_at.desc(), DeviceStateHistory.id.desc())
        )
        return row.new_state if row else None


def get_latest_device_states():
    with SessionLocal() as db:
        devices = db.scalars(select(Device).where(Device.is_active.is_(True))).all()
        result = {}
        for device in devices:
            row = db.scalar(select(DeviceStateHistory).where(
                DeviceStateHistory.device_id == device.id
            ).order_by(DeviceStateHistory.changed_at.desc()))
            result.setdefault(device.room.name, {})[device.name] = row.new_state if row else None
        return result


def register_speaker(name: str, profile_path: Optional[str] = None, role: str = "user", is_guest: bool = False):
    name = (name or "").strip()
    if not name:
        raise ValueError("Ім'я мовця не може бути порожнім")
    with SessionLocal() as db:
        speaker = db.scalar(select(Speaker).where(Speaker.name == name))
        if speaker is None:
            speaker = Speaker(name=name, role=role, is_guest=is_guest, profile_path=profile_path)
            db.add(speaker)
        else:
            speaker.role = role
            speaker.is_guest = is_guest
            if profile_path is not None:
                speaker.profile_path = profile_path
        db.commit()
        db.refresh(speaker)
        return speaker.id

def get_or_create_speaker(name: str, profile_path: Optional[str] = None):
    name = name or "Гість"
    with SessionLocal() as db:
        speaker = db.scalar(select(Speaker).where(Speaker.name == name))
        if speaker is None:
            speaker = Speaker(
                name=name,
                role="guest" if name == "Гість" else "user",
                is_guest=(name == "Гість"),
                profile_path=profile_path,
            )
            db.add(speaker)
        elif profile_path is not None:
            speaker.profile_path = profile_path
        speaker.last_seen_at = utc_now()
        db.commit()
        db.refresh(speaker)
        return speaker.id


def start_session(speaker_name: str, trigger_type: str = "wake_word"):
    # Неідентифіковані ручні дії не прив'язуються до конкретного користувача.
    speaker_id = get_or_create_speaker(speaker_name) if speaker_name else None
    with SessionLocal() as db:
        session = Session(
            session_uuid=str(uuid.uuid4()),
            speaker_id=speaker_id,
            trigger_type=trigger_type,
        )
        db.add(session)
        db.commit()
        db.refresh(session)
        return session.id


def finish_session(session_id: int):
    with SessionLocal() as db:
        session = db.get(Session, session_id)
        if session:
            session.ended_at = utc_now()
            db.commit()


def _find_room(db, room_name):
    return db.scalar(select(Room).where(Room.name == room_name)) if room_name else None


def _find_device(db, device_name, room_id=None):
    if not device_name:
        return None
    stmt = select(Device).where(Device.name == device_name, Device.is_active.is_(True))
    if room_id is not None:
        stmt = stmt.where(Device.room_id == room_id)
    return db.scalar(stmt)


def log_command(
    *, session_id: Optional[int], speaker_name: str, raw_text: str,
    normalized_text: Optional[str], intent: Optional[str], confidence: Optional[float],
    classification_source: Optional[str], room_name: Optional[str], device_name: Optional[str],
    requested_action: Optional[str], execution_status: str = "executed",
    execution_result: Optional[str] = None, error_message: Optional[str] = None,
    response_time_ms: Optional[float] = None, trigger_type: str = "wake_word",
    initiated_by: str = "user", speaker_verification_stage: str = "wake_word",
):
    with SessionLocal() as db:
        speaker = db.scalar(select(Speaker).where(Speaker.name == (speaker_name or "Гість")))
        if speaker is None:
            speaker = Speaker(name=speaker_name or "Гість", role="guest", is_guest=True)
            db.add(speaker)
            db.flush()
        speaker.last_seen_at = utc_now()

        room = _find_room(db, room_name)
        device = _find_device(db, device_name, room.id if room else None)

        command = Command(
            session_id=session_id,
            speaker_id=speaker.id,
            room_id=room.id if room else None,
            device_id=device.id if device else None,
            raw_text=raw_text,
            normalized_text=normalized_text,
            intent=intent,
            intent_confidence=confidence,
            classification_source=classification_source,
            requested_action=requested_action,
            trigger_type=trigger_type,
            initiated_by=initiated_by,
            execution_status=execution_status,
            execution_result=execution_result,
            error_message=error_message,
            response_time_ms=response_time_ms,
            speaker_verification_stage=speaker_verification_stage,
            executed_at=utc_now() if execution_status in {"executed", "success"} else None,
        )
        db.add(command)
        db.commit()
        db.refresh(command)
        return command.id


def log_device_state(device_name: str, room_name: str, new_state: str,
                     command_id: Optional[int] = None, source: str = "assistant",
                     changed_by: str = "user"):
    with SessionLocal() as db:
        room = _find_room(db, room_name)
        device = _find_device(db, device_name, room.id if room else None)
        if device is None:
            return None

        previous = db.scalar(
            select(DeviceStateHistory)
            .where(DeviceStateHistory.device_id == device.id)
            .order_by(DeviceStateHistory.changed_at.desc())
        )
        previous_state = previous.new_state if previous else None
        # Запобігання дублюванню записів за відсутності зміни стану.
        if previous_state == new_state:
            return previous.id if previous else None
        entry = DeviceStateHistory(
            device_id=device.id,
            command_id=command_id,
            old_state=previous_state,
            new_state=new_state,
            changed_by=changed_by,
            source=source,
        )
        db.add(entry)
        db.commit()
        return entry.id

#Реєстрація ручного керування пристроєм через графічний інтерфейс.
def log_manual_device_action(device_name: str, room_name: str, state: str, speaker_name: Optional[str] = None):
    action = "Увімкнення" if state in {"on", "open"} else "Вимкнення"
    if device_name in {"Штори", "Двері", "Вікно"}:
        action = "Відкриття" if state == "open" else "Закриття"
    text = f"{action.lower()} {device_name.lower()}"
    speaker_id = get_or_create_speaker(speaker_name) if speaker_name else None
    with SessionLocal() as db:
        room = _find_room(db, room_name)
        device = _find_device(db, device_name, room.id if room else None)
        if device is None:
            return {"success": False, "command_id": None, "error": "Пристрій не знайдено у вказаній кімнаті"}
        previous = db.scalar(select(DeviceStateHistory).where(
            DeviceStateHistory.device_id == device.id
        ).order_by(DeviceStateHistory.changed_at.desc(), DeviceStateHistory.id.desc()))
        previous_state = previous.new_state if previous else None
        already_in_state = previous_state == state

        command = Command(
            speaker_id=speaker_id, room_id=room.id, device_id=device.id,
            raw_text=text, normalized_text=text, intent=f"{action} {device_name}",
            intent_confidence=1.0, classification_source="GUI",
            requested_action=action, trigger_type="gui", initiated_by="gui",
            execution_status="already_in_state" if already_in_state else "executed",
            execution_result=("Пристрій уже у потрібному стані; повторну дію пропущено."
                              if already_in_state else "Змінено через GUI"),
            speaker_verification_stage="not_applicable",
            executed_at=None if already_in_state else utc_now()
        )
        db.add(command)
        db.flush()
        if not already_in_state:
            db.add(DeviceStateHistory(
                device_id=device.id, command_id=command.id, old_state=previous_state,
                new_state=state, changed_by=speaker_name or "gui", source="gui"
            ))
        db.commit()
        return {"success": True, "command_id": command.id, "device": device.name,
                "status": "already_in_state" if already_in_state else "executed"}

def log_prediction(**kwargs):
    with SessionLocal() as db:
        prediction = Prediction(**kwargs)
        db.add(prediction)
        db.commit()
        db.refresh(prediction)
        return prediction.id


def log_learning_event(**kwargs):
    with SessionLocal() as db:
        event = LearningEvent(**kwargs)
        db.add(event)
        db.commit()
        db.refresh(event)
        return event.id


def get_recent_commands(limit: int = 50):
    #Отримання останніх команд без синтетичних записів.
    with SessionLocal() as db:
        rows = db.scalars(
            select(Command)
            .where(Command.initiated_by != "synthetic")
            .order_by(Command.created_at.desc())
            .limit(limit)
        ).all()
        return [
            {
                "id": row.id,
                "speaker": row.speaker.name if row.speaker else "Гість",
                "text": row.raw_text,
                "intent": row.intent,
                "confidence": row.intent_confidence,
                "room": row.room.name if row.room else None,
                "device": row.device.name if row.device else None,
                "status": row.execution_status,
                "created_at": row.created_at,
            }
            for row in rows
        ]

if __name__ == "__main__":
    init_db()
    print(f"БД успішно запущена!")