import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, Integer, String, create_engine, select, update
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .schemas import State


class Conflict(ValueError):
    pass


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"
    email_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    revision: Mapped[int] = mapped_column(Integer, default=1)
    payload: Mapped[dict] = mapped_column(JSON)


class Event(Base):
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email_id: Mapped[str] = mapped_column(String(200), index=True)
    payload: Mapped[dict] = mapped_column(JSON)


@contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(path) + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".jira-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class Store:
    def __init__(self, url, audit_path):
        Path(".runtime").mkdir(exist_ok=True)
        self.engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(self.engine, expire_on_commit=False)
        self.audit_path = Path(audit_path)

    def get(self, email_id):
        with self.session() as session:
            row = session.get(Run, email_id)
            if not row:
                raise KeyError(email_id)
            return State.model_validate(row.payload), row.revision, row.fingerprint

    def ids(self):
        with self.session() as session:
            return list(session.scalars(select(Run.email_id)))

    def save(self, state, fingerprint, expected_revision=None, action="processed"):
        with self.session.begin() as session:
            if expected_revision is None:
                if session.get(Run, state.email.email_id):
                    raise Conflict("Email already processed")
                revision = 1
                session.add(Run(email_id=state.email.email_id, fingerprint=fingerprint,
                                revision=revision, payload=state.model_dump()))
            else:
                revision = expected_revision + 1
                result = session.execute(update(Run).where(Run.email_id == state.email.email_id,
                                         Run.revision == expected_revision).values(
                                             revision=revision, payload=state.model_dump()))
                if result.rowcount != 1:
                    raise Conflict("Stale revision: reload before review")
            payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "action": action,
                       "revision": revision, "state": state.model_dump()}
            session.add(Event(email_id=state.email.email_id, payload=payload))
        # Database event committed first; export can be rebuilt if filesystem is unavailable.
        try:
            with file_lock(self.audit_path):
                with self.audit_path.open("a") as stream:
                    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            pass
        return revision

    def export_audit(self):
        with self.session() as session:
            return list(session.scalars(select(Event.payload).order_by(Event.id)))


class MockJira:
    def __init__(self, path):
        self.path = Path(path)

    def all(self):
        with file_lock(self.path):
            return self._read()

    def _read(self):
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def get(self, key):
        return next((item for item in self.all() if item["issue_key"] == key), None)

    def seed(self, issues):
        with file_lock(self.path):
            if self.path.exists():
                raise Conflict("Mock Jira already exists; seed will not overwrite it")
            atomic_json(self.path, issues)

    def create_approved(self, state, config):
        # Defense in depth: this writer never trusts the proposal or caller alone.
        from .agent import guard_violations
        violations = guard_violations(state, config, creating=True)
        if violations:
            raise ValueError(", ".join(violations))
        key = hashlib.sha256(state.email.email_id.encode()).hexdigest()
        with file_lock(self.path):
            issues = self._read()
            existing = next((i for i in issues if i.get("idempotency_key") == key), None)
            if existing:
                return existing
            used = {i["issue_key"] for i in issues}
            number = 1
            while f"{config.project}-{number}" in used:
                number += 1
            issue = {"issue_key": f"{config.project}-{number}", "idempotency_key": key,
                     "project": config.project, "issue_type": config.issue_type,
                     "summary": state.bug_record.summary.value,
                     "description": state.bug_record.model_dump(),
                     "fields": state.bug_record.model_dump(), "status": "Open", "links": [],
                     "created_at": datetime.now(timezone.utc).isoformat()}
            issues.append(issue)
            atomic_json(self.path, issues)
            return issue
