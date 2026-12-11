"""Локальный SQLite-журнал значимых событий и добровольные снимки событий."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta
import math
import csv
import time
import logging
from pathlib import Path
import re
import sqlite3
from typing import TYPE_CHECKING, Any, Iterator
from uuid import uuid4

from .paths import user_data_dir
from .security import SecurityDecision

if TYPE_CHECKING:
    import numpy as np


SEVERITY = {"SAFE": "INFO", "OWNER_TRACKED": "INFO", "NO_PERSON": "INFO", "UNKNOWN": "WARNING",
            "WARNING": "WARNING", "ALERT": "ERROR"}
_SNAPSHOT_NAME = re.compile(r"^event-\d{8}-\d{6}-\d{6}-[0-9a-f]{32}\.(?:jpg|png)$")
LOGGER = logging.getLogger(__name__)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    state TEXT NOT NULL,
    severity TEXT NOT NULL,
    people_count INTEGER NOT NULL,
    confidence REAL,
    owner_present INTEGER,
    reason TEXT NOT NULL,
    snapshot_path TEXT
);
CREATE INDEX IF NOT EXISTS events_timestamp_idx ON events(timestamp);
CREATE INDEX IF NOT EXISTS events_type_severity_idx ON events(event_type, severity);
"""


class EventError(RuntimeError):
    """Локальное хранилище недоступно; мониторинг может продолжать работу."""


class EventStore:
    """Операция = отдельное соединение, допускающее GUI-чтение и worker-запись."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else user_data_dir() / "events.sqlite3"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connection() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(_SCHEMA)
                # Serialize schema upgrades across worker/GUI/concurrent startups.
                connection.execute("BEGIN IMMEDIATE")
                columns = {row[1] for row in connection.execute("PRAGMA table_info(events)")}
                for name, kind in {"ended_at": "TEXT", "duration_seconds": "REAL", "max_people": "INTEGER",
                                   "max_confidence": "REAL", "mean_confidence": "REAL", "resolution": "TEXT"}.items():
                    if name not in columns:
                        connection.execute(f"ALTER TABLE events ADD COLUMN {name} {kind}")
        except (OSError, sqlite3.Error) as error:
            raise EventError("Не удалось создать журнал. Проверьте доступ к локальной папке данных.") from error

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(self.path, timeout=3.0)
            connection.row_factory = sqlite3.Row
            with connection:
                yield connection
        except sqlite3.Error as error:
            raise EventError("Журнал событий недоступен. Проверьте свободное место и права доступа к папке данных.") from error
        finally:
            if connection is not None:
                connection.close()

    def append(self, event_type: str, decision: SecurityDecision,
               snapshot_path: str | None = None) -> int:
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("Тип события должен быть непустой строкой.")
        if decision.state not in SEVERITY:
            raise ValueError("Неизвестное состояние безопасности.")
        if type(decision.people_count) is not int or decision.people_count < 0:
            raise ValueError("Количество людей должно быть неотрицательным целым числом.")
        if decision.confidence is not None:
            if type(decision.confidence) not in {float, int} or not math.isfinite(decision.confidence):
                raise ValueError("Confidence должен быть конечным числом.")
        owner = None if decision.owner_present is None else int(decision.owner_present)
        timestamp = datetime.now().astimezone().isoformat(timespec="microseconds")
        with self._connection() as connection:
            cursor = connection.execute(
                """INSERT INTO events(timestamp,event_type,state,severity,people_count,
                   confidence,owner_present,reason,snapshot_path) VALUES(?,?,?,?,?,?,?,?,?)""",
                (timestamp, event_type, decision.state, SEVERITY[decision.state],
                 decision.people_count, decision.confidence, owner, decision.reason, snapshot_path),
            )
            return int(cursor.lastrowid)

    def query(self, date_from: str | date | None = None, date_to: str | date | None = None,
              event_type: str | None = None, severity: str | None = None,
              limit: int = 500) -> list[dict[str, Any]]:
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("Лимит журнала должен быть от 1 до 10000.")
        conditions, parameters = [], []
        for value, operator in ((date_from, ">="), (date_to, "<=")):
            if value is not None:
                try:
                    text = value.isoformat() if isinstance(value, date) else str(value)
                    parsed = date.fromisoformat(text).isoformat()
                except ValueError as error:
                    raise ValueError("Дата фильтра должна иметь формат ГГГГ-ММ-ДД.") from error
                conditions.append(f"substr(timestamp,1,10) {operator} ?")
                parameters.append(parsed)
        if date_from is not None and date_to is not None and parameters[0] > parameters[1]:
            raise ValueError("Начальная дата не может быть позже конечной.")
        if event_type:
            conditions.append("event_type = ?")
            parameters.append(event_type)
        if severity:
            conditions.append("severity = ?")
            parameters.append(severity)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        parameters.append(limit)
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM events" + where + " ORDER BY timestamp DESC, id DESC LIMIT ?",
                parameters,
            ).fetchall()
        result = [dict(row) for row in rows]
        for row in result:
            row["owner_present"] = None if row["owner_present"] is None else bool(row["owner_present"])
        return result

    def clear(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA secure_delete=ON")
            connection.execute("DELETE FROM events")
        with self._connection() as connection:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def update_incident(self, event_id, *, duration, people, maximum, mean, ended=False, resolution=None,
                        state=None, reason=None, owner_present=None):
        with self._connection() as connection:
            connection.execute("""UPDATE events SET duration_seconds=?,max_people=?,max_confidence=?,
                mean_confidence=?,ended_at=?,resolution=?,state=COALESCE(?,state),
                severity=COALESCE(?,severity),reason=COALESCE(?,reason),
                owner_present=COALESCE(?,owner_present) WHERE id=?""",
                (duration, people, maximum, mean,
                 datetime.now().astimezone().isoformat() if ended else None, resolution,
                 state, SEVERITY.get(state), reason, owner_present, event_id))

    def recover_interrupted(self):
        with self._connection() as connection:
            connection.execute("""UPDATE events SET ended_at='неизвестно',
                resolution='Предыдущая сессия завершилась некорректно; время окончания неизвестно'
                WHERE event_type='incident' AND ended_at IS NULL""")

    def export_csv(self, path, **filters):
        """Explicit metadata-only export; never exports snapshot paths or templates."""
        fields = ["timestamp", "event_type", "ended_at", "duration_seconds", "state", "severity", "people_count",
                  "max_people", "max_confidence", "mean_confidence", "owner_present", "reason", "resolution"]
        rows = self.query(limit=10000, **filters)
        with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                values = {key: row.get(key) for key in fields}
                # Spreadsheet formula injection protection for imported/diagnostic text.
                for key, value in values.items():
                    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
                        values[key] = "'" + value
                writer.writerow(values)
        return len(rows)


class IncidentRecorder:
    """One incident across WARNING/ALERT/uncertain gaps; bounded periodic writes."""
    def __init__(self, store, clock=time.monotonic, on_error=None):
        self.store, self.clock = store, clock
        self.active = None
        self.on_error = on_error or (lambda _: None)

    def _failed(self):
        LOGGER.exception("Incident storage operation failed")
        self.on_error("Не удалось обновить журнал события. Мониторинг и уведомления продолжают работать.")

    def observe(self, decision, snapshot_factory=None):
        now = self.clock()
        event = None
        if self.active is None and decision.changed and decision.state in {"WARNING", "ALERT"}:
            # Reserve the episode before I/O: a disk error must neither suppress
            # the notification nor produce another snapshot on a later transition.
            self.active = {"id": None, "started": now, "written": now, "people": 0,
                           "scores": 0, "total": 0., "maximum": None, "token": uuid4().hex,
                           "state": decision.state, "reason": decision.reason, "owner": decision.owner_present,
                           "kind": getattr(decision, "kind", "UNCERTAIN")}
            try:
                snapshot = snapshot_factory() if snapshot_factory else None
                if self.store:
                    self.active["id"] = self.store.append("incident", decision, snapshot)
            except Exception:
                self._failed()
            event = {"id": self.active["token"], "state": decision.state, "reason": decision.reason,
                     "people_count": decision.people_count}
        if self.active is not None:
            current = self.active
            risky = decision.settled and decision.state in {"WARNING", "ALERT"}
            if decision.state == "ALERT" and decision.changed:
                escalated = current["state"] != "ALERT"
                current.update(state="ALERT", reason=decision.reason, owner=decision.owner_present,
                               kind=getattr(decision, "kind", "UNCERTAIN"))
                if escalated:
                    # Keep the same journal episode and snapshot. A separate,
                    # deterministic notification token lets one confirmed
                    # escalation pass deduplication without repeating later.
                    event = {"id": current["token"] + ":ALERT", "episode_id": current["token"],
                             "state": "ALERT", "reason": decision.reason,
                             "people_count": decision.people_count}
            elif (decision.state == "ALERT" and current["state"] == "ALERT"
                  and current.get("kind") == "UNVERIFIED_PERSON"
                  and getattr(decision, "kind", None) == "NON_OWNER"):
                # Biometric evidence can become available within an existing
                # timeout alert. Refine the journal reason without a new toast.
                current.update(reason=decision.reason, owner=decision.owner_present, kind="NON_OWNER")
            if risky:
                current["people"] = max(current["people"], decision.people_count)
            if risky and decision.confidence is not None:
                current["scores"] += 1
                current["total"] += decision.confidence
                current["maximum"] = max(current["maximum"] or 0, decision.confidence)
            ended = decision.changed and decision.state in {"SAFE", "NO_PERSON"}
            if ended or now - current["written"] >= 2:
                self.flush(ended=ended, reason=decision.reason if ended else None)
        return event

    def flush(self, *, ended=False, reason=None):
        if self.active is None:
            return
        current = self.active
        current["written"] = self.clock()
        try:
            if self.store and current["id"] is not None:
                self.store.update_incident(current["id"], duration=max(0, current["written"]-current["started"]),
                    people=current["people"], maximum=current["maximum"],
                    mean=current["total"]/current["scores"] if current["scores"] else None,
                    ended=ended, resolution=reason, state=current["state"],
                    reason=current["reason"], owner_present=current["owner"])
        except Exception:
            self._failed()
        finally:
            if ended:
                self.active = None


class SnapshotStore:
    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory) if directory is not None else user_data_dir() / "snapshots"

    def save(self, frame: np.ndarray) -> str:
        import cv2
        from .detection import validate_frame

        validate_frame(frame)
        path: Path | None = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            encoded, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not encoded:
                raise EventError("Не удалось подготовить снимок события.")
            name = datetime.now().strftime("event-%Y%m%d-%H%M%S-%f-") + uuid4().hex + ".jpg"
            path = self.directory / name
            # Bytes API поддерживает Unicode-пути Windows независимо от cv2.imwrite.
            with path.open("xb") as stream:
                stream.write(data.tobytes())
            return str(path.resolve())
        except (OSError, cv2.error) as error:
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise EventError("Не удалось сохранить снимок. Проверьте свободное место и доступ к папке данных.") from error

    def _files(self) -> list[Path]:
        if not self.directory.exists():
            return []
        root = self.directory.resolve()
        return [path for path in self.directory.iterdir()
                if _SNAPSHOT_NAME.fullmatch(path.name) and not path.is_symlink()
                and path.is_file() and path.resolve().parent == root]

    def prune(self, retention_days: int) -> int:
        if type(retention_days) is not int or retention_days < 1:
            raise ValueError("Срок хранения должен быть положительным целым числом дней.")
        cutoff = (datetime.now().astimezone() - timedelta(days=retention_days)).timestamp()
        try:
            removed = 0
            for path in self._files():
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink(missing_ok=True)
                        removed += 1
                except FileNotFoundError:
                    pass  # Concurrent explicit cleanup already removed it.
            return removed
        except OSError as error:
            raise EventError("Не удалось удалить старые снимки. Проверьте доступ к папке снимков.") from error

    def clear(self) -> int:
        try:
            files = self._files()
            for path in files:
                path.unlink(missing_ok=True)
            return len(files)
        except OSError as error:
            raise EventError("Не удалось удалить снимки. Проверьте доступ к папке снимков.") from error
