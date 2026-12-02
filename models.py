import os
from datetime import datetime
from typing import Optional

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, JSON, Boolean, inspect, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import declarative_base, sessionmaker, scoped_session, relationship


Base = declarative_base()
_engine = None
SessionLocal = None

db_session = scoped_session(sessionmaker())


def _resolve_database_url(database_url: Optional[str] = None, *, production: bool = False) -> URL:
    raw_url = (database_url or os.getenv("DATABASE_URL", "")).strip()
    if not raw_url:
        if production:
            raise RuntimeError(
                "DATABASE_URL must be set to a Neon PostgreSQL connection string in production."
            )
        raw_url = "sqlite:///dev.db"

    try:
        url = make_url(raw_url)
    except Exception as exc:
        raise RuntimeError("DATABASE_URL is not a valid SQLAlchemy connection URL.") from exc

    # Accept legacy provider URLs while keeping Neon credentials safely URL-encoded.
    if url.drivername == "postgres":
        url = url.set(drivername="postgresql")

    backend = url.get_backend_name()
    if production and backend != "postgresql":
        raise RuntimeError("Production DATABASE_URL must use PostgreSQL; SQLite is for local development only.")

    if backend == "postgresql":
        # Neon requires TLS. Preserve all parameters supplied by Neon's Connect dialog.
        query = dict(url.query)
        query.setdefault("sslmode", "require")
        url = url.set(query=query)

    return url


def init_engine_and_session(database_url: Optional[str] = None, *, production: bool = False) -> None:
    global _engine, SessionLocal
    resolved_url = _resolve_database_url(database_url, production=production)
    echo_sql = os.getenv("SQL_ECHO", "0") == "1"
    print("[DB] Attempting database connection")
    engine_options = {
        "echo": echo_sql,
        "future": True,
        "pool_pre_ping": True,
    }
    if resolved_url.get_backend_name() == "postgresql":
        pool_size = int(os.getenv("DB_POOL_SIZE", "2"))
        max_overflow = int(os.getenv("DB_MAX_OVERFLOW", "0"))
        pool_recycle = int(os.getenv("DB_POOL_RECYCLE_SECONDS", "300"))
        if pool_size < 1 or max_overflow < 0 or pool_recycle < 0:
            raise ValueError("DB_POOL_SIZE must be positive; DB_MAX_OVERFLOW and DB_POOL_RECYCLE_SECONDS cannot be negative.")
        engine_options.update({
            "pool_size": pool_size,
            "max_overflow": max_overflow,
            "pool_recycle": pool_recycle,
        })
    _engine = create_engine(resolved_url, **engine_options)
    try:
        with _engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("[DB] Connected successfully")
    except Exception as exc:
        print("[DB] Connection failed")
        raise
    SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    db_session.configure(bind=_engine)
    Base.metadata.create_all(_engine)
    print("[DB] Migrations ensured (tables created if missing)")
    # Lightweight compatibility migration for User fields added after the first schema.
    try:
        columns = {column["name"] for column in inspect(_engine).get_columns("users")}
        additions = {
            "email": "VARCHAR(255)",
            "name": "VARCHAR(255)",
            "height_cm": "DOUBLE PRECISION",
            "weight_kg": "DOUBLE PRECISION",
            # Existing accounts predate email verification and remain trusted.
            "email_verified": "BOOLEAN NOT NULL DEFAULT TRUE",
            "auth_version": "INTEGER NOT NULL DEFAULT 0",
        }
        with _engine.begin() as conn:
            for column_name, sql_type in additions.items():
                if column_name not in columns:
                    conn.execute(text(f"ALTER TABLE users ADD COLUMN {column_name} {sql_type}"))
        attempt_columns = {column["name"] for column in inspect(_engine).get_columns("attempt_logs")}
        with _engine.begin() as conn:
            if "deleted_at" not in attempt_columns:
                conn.execute(text("ALTER TABLE attempt_logs ADD COLUMN deleted_at TIMESTAMP NULL"))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_attempt_logs_deleted_at ON attempt_logs (deleted_at)"
            ))
        print("[DB] User and workout history columns ensured")
    except Exception:
        print("[DB] Compatibility migration skipped; inspect the database schema.")


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    username = Column(String(255), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, nullable=True)
    name = Column(String(255), nullable=True)
    height_cm = Column(Float, nullable=True)
    weight_kg = Column(Float, nullable=True)
    email_verified = Column(Boolean, nullable=False, default=False)
    auth_version = Column(Integer, nullable=False, default=0)


class AuthOtpChallenge(Base):
    __tablename__ = "auth_otp_challenges"

    id = Column(Integer, primary_key=True)
    email = Column(String(255), nullable=False, index=True)
    purpose = Column(String(32), nullable=False, index=True)
    code_hash = Column(String(64), nullable=False)
    payload_json = Column(JSON, nullable=True)
    expires_at = Column(DateTime, nullable=False)
    attempt_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class Exercise(Base):
    __tablename__ = "exercises"

    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    metadata_json = Column(JSON, nullable=True)
    default_tolerance = Column(Float, default=15.0)

    attempts = relationship("AttemptLog", back_populates="exercise")


class AttemptLog(Base):
    __tablename__ = "attempt_logs"

    id = Column(Integer, primary_key=True)
    exercise_id = Column(Integer, ForeignKey("exercises.id"), nullable=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    deleted_at = Column(DateTime, nullable=True, index=True)
    score = Column(Float, default=0.0, nullable=False)
    suggestions_json = Column(JSON, nullable=True)
    landmarks_json = Column(JSON, nullable=True)

    exercise = relationship("Exercise", back_populates="attempts")
    user = relationship("User")
