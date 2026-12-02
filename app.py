import os
import base64
import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta
from typing import Optional

from flask import Flask, Response, jsonify, request
from werkzeug.security import generate_password_hash, check_password_hash
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from flask_cors import CORS
import requests

# Support running both as a package (python -m server.app) and as a script (python server/app.py)
try:
    from .models import db_session, init_engine_and_session, Exercise, AttemptLog, User, AuthOtpChallenge
    from . import azure_client
    from .email_service import is_email_delivery_configured, send_otp_email
except Exception:  # fallback when __package__ is None
    from models import db_session, init_engine_and_session, Exercise, AttemptLog, User, AuthOtpChallenge  # type: ignore
    import azure_client  # type: ignore
    from email_service import is_email_delivery_configured, send_otp_email  # type: ignore

# Minimal default catalog to populate dropdown without Azure
DEFAULT_EXERCISES = [
    {
        "name": "Warrior II",
        "metadata_json": {
            "tolerances": {
                "left_knee_target": 90, "left_knee": 15,
                "right_knee_target": 90, "right_knee": 15,
                "torso_tilt_target": 0, "torso_tilt": 15,
            }
        },
        "default_tolerance": 15.0,
    },
    {
        "name": "Tree Pose",
        "metadata_json": {
            "tolerances": {
                "left_knee_target": 45, "left_knee": 20,
                "right_knee_target": 180, "right_knee": 20,
                "torso_tilt_target": 0, "torso_tilt": 15,
            }
        },
        "default_tolerance": 20.0,
    },
    {
        "name": "Chair Pose",
        "metadata_json": {
            "tolerances": {
                "left_knee_target": 100, "left_knee": 15,
                "right_knee_target": 100, "right_knee": 15,
                "torso_tilt_target": 10, "torso_tilt": 15,
            }
        },
        "default_tolerance": 15.0,
    },
    {
        "name": "Squat",
        "metadata_json": {
            "tolerances": {
                "left_knee_target": 100, "left_knee": 15,
                "right_knee_target": 100, "right_knee": 15,
                "torso_tilt_target": 10, "torso_tilt": 15,
            }
        },
        "default_tolerance": 15.0,
    },
    {
        "name": "Lunge",
        "metadata_json": {
            "tolerances": {
                "left_knee_target": 90, "left_knee": 15,
                "right_knee_target": 160, "right_knee": 20,
                "torso_tilt_target": 5, "torso_tilt": 15,
            }
        },
        "default_tolerance": 15.0,
    },
    {
        "name": "Push-up",
        "metadata_json": {
            "tolerances": {
                "left_elbow_target": 160, "left_elbow": 20,
                "right_elbow_target": 160, "right_elbow": 20,
                "torso_tilt_target": 0, "torso_tilt": 10,
            }
        },
        "default_tolerance": 20.0,
    },
    {
        "name": "Dumbbell Curl",
        "metadata_json": {"category": "fat-burning", "equipment": "dumbbells", "counter": "reps"},
        "default_tolerance": 20.0,
    },
    {
        "name": "Dumbbell Shoulder Press",
        "metadata_json": {"category": "fat-burning", "equipment": "dumbbells", "counter": "reps"},
        "default_tolerance": 20.0,
    },
    {
        "name": "Jumping Jacks",
        "metadata_json": {"category": "fat-burning", "equipment": "none", "counter": "reps"},
        "default_tolerance": 20.0,
    },
    {
        "name": "Dips",
        "metadata_json": {"category": "fat-burning", "equipment": "chair or dip bars", "counter": "reps"},
        "default_tolerance": 20.0,
    },
]

SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
SARVAM_LANGUAGE_CODES = {
    "en": "en-IN",
    "hi": "hi-IN",
    "mr": "mr-IN",
    "kn": "kn-IN",
    "ta": "ta-IN",
    "ml": "ml-IN",
    # Bulbul does not list Bhojpuri as a supported target language. The app
    # uses its Hindi voice for Bhojpuri text as a best-effort fallback.
    "bho": "hi-IN",
}
SARVAM_NATIVE_LANGUAGES = ["en", "hi", "mr", "kn", "ta", "ml"]
SUPPORTED_TTS_LANGUAGES = tuple(SARVAM_LANGUAGE_CODES)
SARVAM_V4_SPEAKERS = {
    "en": {"female": "simran_en_edtech", "male": "shubh_en_sports"},
    "hi": {"female": "ishita_hi_edtech", "male": "rahul_hi_conversational"},
    "mr": {"female": "ishita_mr_conversational", "male": "soham_mr_narration"},
    "kn": {"female": "chaitra_kn_conversation", "male": "chetan_kn_conversation"},
    # v4 accepts any supported language_code with a persona, so use the
    # consistent English persona where the catalog has no dedicated Tamil/Malayalam pair.
    "ta": {"female": "simran_en_edtech", "male": "shubh_en_sports"},
    "ml": {"female": "simran_en_edtech", "male": "shubh_en_sports"},
    "bho": {"female": "ishita_hi_edtech", "male": "rahul_hi_conversational"},
}


def _tts_configuration() -> dict:
    sarvam_key = os.getenv("SARVAM_API_KEY", "").strip()
    if sarvam_key:
        model = os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash").strip() or "bulbul:v4-flash"
        return {
            "provider": "Sarvam Bulbul v4 Flash" if model == "bulbul:v4-flash" else "Sarvam Bulbul",
            "configured": True,
            # Sarvam does not provide a TTS health probe; actual access is
            # confirmed when a user previews or requests a spoken cue.
            "reachable": None,
            "languages": SARVAM_NATIVE_LANGUAGES,
            "fallback_languages": ["bho"],
            "mode": "sarvam",
            "model": model,
        }

    speech_url = os.getenv("TTS_API_URL", "").strip()
    if not speech_url:
        return {
            "provider": None,
            "configured": False,
            "reachable": False,
            "languages": [],
            "fallback_languages": [],
            "mode": None,
        }

    health_url = os.getenv("TTS_HEALTH_URL", "").strip()
    if not health_url:
        health_url = re.sub(r"/v1/audio/speech/?$", "/health", speech_url)
    reachable = False
    if health_url and health_url != speech_url:
        try:
            health_headers = {}
            health_api_key = os.getenv("TTS_API_KEY", "").strip()
            if health_api_key:
                health_headers["Authorization"] = f"Bearer {health_api_key}"
            reachable = requests.get(health_url, headers=health_headers, timeout=(1.5, 2.5)).ok
        except requests.RequestException:
            reachable = False
    return {
        "provider": "Svara-compatible TTS",
        "configured": True,
        "reachable": reachable,
        "languages": list(SUPPORTED_TTS_LANGUAGES),
        "fallback_languages": [],
        "mode": "openai-compatible",
    }


def create_app() -> Flask:
    app = Flask(__name__)
    allowed_origins = [origin.strip() for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",") if origin.strip()]
    CORS(app, resources={r"/api/*": {"origins": allowed_origins}}, supports_credentials=False)

    production = os.getenv("APP_ENV", "development").lower() == "production"
    secret_key = os.getenv("FLASK_SECRET_KEY", "").strip()
    if production and len(secret_key) < 32:
        raise RuntimeError("FLASK_SECRET_KEY must be set to at least 32 characters in production.")
    app.config["SECRET_KEY"] = secret_key or "pose-coach-local-development-only"
    app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_CONTENT_LENGTH", str(8 * 1024 * 1024)))
    token_serializer = URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="pose-coach-auth-v1")
    token_max_age = int(os.getenv("AUTH_TOKEN_TTL_SECONDS", str(30 * 24 * 60 * 60)))

    init_engine_and_session(os.getenv("DATABASE_URL"), production=production)

    # Seed missing defaults so existing Neon databases also receive new catalog entries.
    existing_exercise_names = {
        (name or "").strip().casefold()
        for (name,) in db_session.query(Exercise.name).all()
    }
    added_exercises = False
    for item in DEFAULT_EXERCISES:
        if item["name"].casefold() in existing_exercise_names:
            continue
        db_session.add(Exercise(
            name=item["name"],
            metadata_json=item.get("metadata_json"),
            default_tolerance=item.get("default_tolerance", 15.0),
        ))
        added_exercises = True
    if added_exercises:
        db_session.commit()

    def _require_auth():
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return None
        token = auth.split(" ", 1)[1]
        try:
            payload = token_serializer.loads(token, max_age=token_max_age)
        except (BadSignature, SignatureExpired):
            return None
        if not isinstance(payload, dict):
            return None
        user_id = payload.get("user_id")
        user = db_session.get(User, int(user_id)) if user_id else None
        if not user or int(payload.get("auth_version", 0)) != user.auth_version:
            return None
        return user.id

    def _otp_digest(email: str, purpose: str, code: str) -> str:
        message = f"{purpose}:{email}:{code}".encode("utf-8")
        return hmac.new(app.config["SECRET_KEY"].encode("utf-8"), message, hashlib.sha256).hexdigest()

    def _issue_otp(email: str, purpose: str, payload: Optional[dict] = None):
        now = datetime.utcnow()
        challenge = db_session.query(AuthOtpChallenge).filter_by(email=email, purpose=purpose).first()
        if challenge and (now - challenge.created_at).total_seconds() < 60:
            return None, (jsonify({"error": "Wait a minute before requesting another code."}), 429)

        code = f"{secrets.randbelow(1_000_000):06d}"
        try:
            send_otp_email(email, code, purpose)
        except Exception as error:
            app.logger.warning("Email OTP delivery failed (%s)", type(error).__name__)
            return None, (jsonify({"error": "Could not send the email code. Check the email service configuration and try again."}), 502)

        if challenge is None:
            challenge = AuthOtpChallenge(email=email, purpose=purpose)
            db_session.add(challenge)
        challenge.code_hash = _otp_digest(email, purpose, code)
        challenge.payload_json = payload
        challenge.expires_at = now + timedelta(minutes=10)
        challenge.attempt_count = 0
        challenge.created_at = now
        db_session.commit()
        return challenge, None

    def _check_otp(email: str, purpose: str, code: str):
        challenge = db_session.query(AuthOtpChallenge).filter_by(email=email, purpose=purpose).first()
        if challenge is None:
            return None, "No active code was found. Request a new one."
        now = datetime.utcnow()
        if challenge.expires_at <= now:
            db_session.delete(challenge)
            db_session.commit()
            return None, "That code expired. Request a new one."
        if challenge.attempt_count >= 5:
            db_session.delete(challenge)
            db_session.commit()
            return None, "Too many attempts. Request a new code."
        expected = _otp_digest(email, purpose, code)
        if not hmac.compare_digest(challenge.code_hash, expected):
            challenge.attempt_count += 1
            if challenge.attempt_count >= 5:
                db_session.delete(challenge)
            db_session.commit()
            return None, "That code is incorrect. Check it and try again."
        return challenge, None

    def _login_response(user: User):
        token = token_serializer.dumps({"user_id": user.id, "auth_version": user.auth_version})
        return jsonify({"token": token, "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "name": user.name,
            "height_cm": user.height_cm,
            "weight_kg": user.weight_kg,
        }})

    @app.post("/api/v1/auth/register")
    def register():
        data = request.get_json(silent=True) or {}
        email = (data.get("email") or data.get("username") or "").strip().lower()
        password = str(data.get("password") or "")
        name = (data.get("name") or "").strip()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            return jsonify({"error": "Enter a valid email address."}), 400
        if len(password) < 8:
            return jsonify({"error": "Password must be at least 8 characters."}), 400
        if db_session.query(User).filter((User.username == email) | (User.email == email)).first():
            return jsonify({"error": "An account already exists for this email."}), 409
        if not is_email_delivery_configured():
            return jsonify({"error": "Email OTP is not configured. Add your Gmail SMTP App Password to the server environment."}), 503

        payload = {
            "password_hash": generate_password_hash(password),
            "name": name,
        }
        _, error = _issue_otp(email, "register", payload)
        if error:
            return error
        return jsonify({"message": "A verification code was sent to your email."}), 202

    @app.post("/api/v1/auth/register/verify-otp")
    def verify_registration_otp():
        data = request.get_json(silent=True) or {}
        email = (data.get("email") or "").strip().lower()
        code = re.sub(r"\s+", "", str(data.get("code") or ""))
        if not re.fullmatch(r"\d{6}", code):
            return jsonify({"error": "Enter the six-digit code from your email."}), 400
        challenge, error = _check_otp(email, "register", code)
        if error:
            return jsonify({"error": error}), 400
        if db_session.query(User).filter((User.username == email) | (User.email == email)).first():
            db_session.delete(challenge)
            db_session.commit()
            return jsonify({"error": "An account already exists for this email."}), 409
        payload = challenge.payload_json or {}
        if not payload.get("password_hash"):
            db_session.delete(challenge)
            db_session.commit()
            return jsonify({"error": "Registration expired. Start again."}), 400
        user = User(
            username=email,
            password_hash=payload["password_hash"],
            email=email,
            name=payload.get("name") or None,
            email_verified=True,
        )
        db_session.add(user)
        db_session.delete(challenge)
        db_session.commit()
        response = _login_response(user)
        response.status_code = 201
        return response

    @app.post("/api/v1/auth/login")
    def login():
        data = request.get_json(silent=True) or {}
        username = (data.get("username") or "").strip().lower()
        password = str(data.get("password") or "")
        user = db_session.query(User).filter_by(username=username).first()
        if not user or not check_password_hash(user.password_hash, password):
            return jsonify({"error": "invalid credentials"}), 401
        if not user.email_verified:
            return jsonify({"error": "Verify your email with the code we sent before signing in."}), 403
        return _login_response(user)

    @app.post("/api/v1/auth/password/forgot")
    def request_password_reset():
        if not is_email_delivery_configured():
            return jsonify({"error": "Email OTP is not configured on the server."}), 503
        data = request.get_json(silent=True) or {}
        email = (data.get("email") or "").strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            return jsonify({"error": "Enter a valid email address."}), 400

        user = db_session.query(User).filter_by(email=email, email_verified=True).first()
        if user:
            _, error = _issue_otp(email, "password-reset")
            if error:
                app.logger.info("Password reset code was not sent (HTTP %s)", error[1])
        # Do not reveal whether an address has an account.
        return jsonify({"message": "If an account exists for that email, a reset code has been sent."}), 202

    @app.post("/api/v1/auth/password/reset")
    def reset_password():
        data = request.get_json(silent=True) or {}
        email = (data.get("email") or "").strip().lower()
        code = re.sub(r"\s+", "", str(data.get("code") or ""))
        password = str(data.get("password") or "")
        if len(password) < 8:
            return jsonify({"error": "Password must be at least 8 characters."}), 400
        if not re.fullmatch(r"\d{6}", code):
            return jsonify({"error": "Enter the six-digit code from your email."}), 400
        challenge, error = _check_otp(email, "password-reset", code)
        if error:
            return jsonify({"error": error}), 400
        user = db_session.query(User).filter_by(email=email, email_verified=True).first()
        if not user:
            db_session.delete(challenge)
            db_session.commit()
            return jsonify({"error": "That code is invalid or expired."}), 400
        user.password_hash = generate_password_hash(password)
        user.auth_version += 1
        db_session.delete(challenge)
        db_session.commit()
        return jsonify({"message": "Password reset. You can now sign in."}), 200

    @app.get("/api/v1/profile")
    def get_profile():
        user_id = _require_auth()
        if not user_id:
            return jsonify({"error": "unauthorized"}), 401
        user = db_session.get(User, int(user_id))
        if not user:
            return jsonify({"error": "not found"}), 404
        return jsonify({"id": user.id, "username": user.username, "email": user.email, "name": user.name, "height_cm": user.height_cm, "weight_kg": user.weight_kg})

    @app.put("/api/v1/profile")
    def update_profile():
        user_id = _require_auth()
        if not user_id:
            return jsonify({"error": "unauthorized"}), 401
        data = request.get_json(silent=True) or {}
        user = db_session.get(User, int(user_id))
        if not user:
            return jsonify({"error": "not found"}), 404
        email = (data.get("email", user.email) or "").strip().lower()
        if email != (user.email or "").lower():
            return jsonify({"error": "Email changes require a separate verification flow."}), 400
        user.name = data.get("name", user.name)
        user.height_cm = data.get("height_cm", user.height_cm)
        user.weight_kg = data.get("weight_kg", user.weight_kg)
        db_session.commit()
        return jsonify({"ok": True})

    @app.get("/api/v1/health")
    def health() -> tuple:
        speech = _tts_configuration()
        return jsonify({"status": "ok", "speech_configured": speech["configured"], "speech_provider": speech["provider"]}), 200

    @app.get("/api/v1/tts/status")
    def tts_status() -> tuple:
        configuration = _tts_configuration()
        voices = [f"{language}_{gender}" for language in SUPPORTED_TTS_LANGUAGES for gender in ("female", "male")]
        return jsonify({**configuration, "voices": voices}), 200

    @app.post("/api/v1/tts/speech")
    def synthesize_speech():
        if not _require_auth():
            return jsonify({"error": "Sign in to use spoken coaching."}), 401
        configuration = _tts_configuration()
        if not configuration["configured"]:
            return jsonify({"error": "Natural speech is not configured. Add SARVAM_API_KEY or configure TTS_API_URL on the server."}), 503

        data = request.get_json(silent=True) or {}
        spoken_text = str(data.get("input", "")).strip()
        voice = str(data.get("voice", "")).strip().lower()
        allowed_voices = {
            f"{language}_{gender}"
            for language in SUPPORTED_TTS_LANGUAGES
            for gender in ("female", "male")
        }
        allowed_voices.update({"bho_female", "bho_male"})
        if not spoken_text or len(spoken_text) > 600:
            return jsonify({"error": "Speech text must contain 1 to 600 characters."}), 400
        if voice not in allowed_voices:
            return jsonify({"error": "The selected language voice is not supported."}), 400

        language, gender = voice.rsplit("_", 1)
        if configuration["mode"] == "sarvam":
            api_key = os.getenv("SARVAM_API_KEY", "").strip()
            model = configuration.get("model", "bulbul:v4-flash")
            if model == "bulbul:v4-flash":
                speaker = SARVAM_V4_SPEAKERS[language][gender]
            else:
                # Bulbul v3 accepts its classic short speaker IDs.
                speaker = "shubh" if gender == "male" else "priya"
            payload = {
                "model": model,
                "text": spoken_text,
                "language_code": SARVAM_LANGUAGE_CODES[language],
                "speaker": speaker,
                "pace": 0.94,
                "speech_sample_rate": 22050,
            }
            try:
                upstream = requests.post(
                    os.getenv("SARVAM_TTS_URL", SARVAM_TTS_URL).strip(),
                    json=payload,
                    headers={"Content-Type": "application/json", "api-subscription-key": api_key},
                    timeout=(5, 60),
                )
            except requests.RequestException:
                app.logger.exception("Sarvam text-to-speech request failed")
                return jsonify({"error": "Could not connect to the configured voice provider."}), 502
            if not upstream.ok:
                app.logger.warning("Sarvam text-to-speech returned status %s", upstream.status_code)
                return jsonify({"error": "The voice provider rejected this request. Check the API key and selected language."}), 502
            try:
                audio_items = upstream.json().get("audios") or []
                audio_bytes = base64.b64decode(audio_items[0], validate=True)
                if not audio_bytes:
                    raise ValueError("empty audio")
            except (ValueError, IndexError, TypeError, requests.exceptions.JSONDecodeError):
                app.logger.warning("Sarvam text-to-speech returned an invalid audio response")
                return jsonify({"error": "The voice provider returned an invalid audio response."}), 502
            return Response(
                audio_bytes,
                mimetype="audio/wav",
                headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
            )

        upstream_url = os.getenv("TTS_API_URL", "").strip()
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("TTS_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": os.getenv("TTS_MODEL", "svara-tts-v1"),
            "input": spoken_text,
            "voice": voice,
            "response_format": "mp3",
        }
        try:
            upstream = requests.post(upstream_url, json=payload, headers=headers, timeout=(5, 60))
        except requests.RequestException:
            app.logger.exception("Text-to-speech service request failed")
            return jsonify({"error": "Could not connect to the configured speech service."}), 502
        if not upstream.ok:
            app.logger.warning("Text-to-speech service returned status %s", upstream.status_code)
            return jsonify({"error": "The configured speech service rejected this voice request."}), 502
        content_type = upstream.headers.get("Content-Type", "audio/mpeg").split(";", 1)[0]
        if not content_type.startswith("audio/"):
            return jsonify({"error": "The speech service did not return an audio file."}), 502
        return Response(
            upstream.content,
            mimetype=content_type,
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/api/v1/exercises")
    def list_exercises() -> tuple:
        exercise_id = request.args.get("exercise_id")
        if exercise_id:
            exercise = db_session.get(Exercise, int(exercise_id))
            if exercise is None:
                try:
                    template = azure_client.get_exercise_template(exercise_id)
                except Exception:
                    template = None
                if template is None:
                    return jsonify({"error": "Exercise not found"}), 404
                return jsonify({"exercise": template}), 200

            return jsonify({
                "exercise": {
                    "id": exercise.id,
                    "name": exercise.name,
                    "metadata_json": exercise.metadata_json,
                    "default_tolerance": exercise.default_tolerance,
                }
            }), 200

        rows = db_session.query(Exercise).all()
        payload = [
            {
                "id": r.id,
                "name": r.name,
                "metadata_json": r.metadata_json,
                "default_tolerance": r.default_tolerance,
            }
            for r in rows
        ]
        return jsonify({"exercises": payload}), 200

    @app.post("/api/v1/pose/analyze")
    def analyze_pose() -> tuple:
        return jsonify({
            "error": "Pose analysis runs on-device in the frontend. Redeploy the latest client to use it."
        }), 410

    @app.post("/api/v1/logs")
    def create_log() -> tuple:
        data = request.get_json(silent=True) or {}
        user_id_from_token = _require_auth()
        if not user_id_from_token:
            return jsonify({"error": "unauthorized"}), 401
        try:
            exercise_id = int(data.get("exercise_id")) if data.get("exercise_id") is not None else None
            user_id = user_id_from_token
            score = float(data.get("score", 0))
            suggestions_json = data.get("suggestions", [])
            landmarks_json = data.get("landmarks", [])
        except Exception as exc:
            return jsonify({"error": f"Invalid payload: {exc}"}), 400

        attempt = AttemptLog(
            exercise_id=exercise_id,
            user_id=user_id,
            timestamp=datetime.utcnow(),
            score=score,
            suggestions_json=suggestions_json,
            landmarks_json=landmarks_json,
        )
        db_session.add(attempt)
        db_session.commit()

        return jsonify({"id": attempt.id}), 201

    @app.get("/api/v1/logs")
    def list_logs() -> tuple:
        user_id = _require_auth()
        if not user_id:
            return jsonify({"error": "unauthorized"}), 401
        q = db_session.query(AttemptLog)
        if user_id:
            q = q.filter(
                AttemptLog.user_id == int(user_id),
                AttemptLog.deleted_at.is_(None),
            )
        rows = q.order_by(AttemptLog.timestamp.desc()).limit(1000).all()
        hidden_count = db_session.query(AttemptLog).filter(
            AttemptLog.user_id == int(user_id),
            AttemptLog.deleted_at.is_not(None),
        ).count()
        payload = [
            {
                "id": r.id,
                "exercise_id": r.exercise_id,
                "exercise": r.exercise.name if r.exercise else None,
                "user_id": r.user_id,
                "timestamp": r.timestamp.isoformat() + "Z",
                "score": r.score,
                "suggestions": r.suggestions_json,
                "landmarks": r.landmarks_json,
            }
            for r in rows
        ]
        return jsonify({"logs": payload, "hidden_count": hidden_count}), 200

    @app.delete("/api/v1/logs")
    def hide_all_logs() -> tuple:
        user_id = _require_auth()
        if not user_id:
            return jsonify({"error": "unauthorized"}), 401
        hidden_count = db_session.query(AttemptLog).filter(
            AttemptLog.user_id == int(user_id),
            AttemptLog.deleted_at.is_(None),
        ).update({AttemptLog.deleted_at: datetime.utcnow()}, synchronize_session=False)
        db_session.commit()
        return jsonify({"hidden_count": hidden_count}), 200

    @app.post("/api/v1/logs/restore")
    def restore_hidden_logs() -> tuple:
        user_id = _require_auth()
        if not user_id:
            return jsonify({"error": "unauthorized"}), 401
        restored_count = db_session.query(AttemptLog).filter(
            AttemptLog.user_id == int(user_id),
            AttemptLog.deleted_at.is_not(None),
        ).update({AttemptLog.deleted_at: None}, synchronize_session=False)
        db_session.commit()
        return jsonify({"restored_count": restored_count}), 200

    @app.teardown_appcontext
    def shutdown_session(exception=None):
        try:
            db_session.remove()
        except Exception:
            pass

    @app.errorhandler(413)
    def payload_too_large(_error):
        return jsonify({"error": "Request is too large."}), 413

    return app


# Vercel's Flask runtime discovers the application through a module-level
# Flask instance named `app`. Render/Gunicorn can use the same WSGI instance.
app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5001"))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("APP_ENV", "development").lower() != "production")
