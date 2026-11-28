#!/usr/bin/env python3
#               Flask + SQLite + Socket.IO backend
"""
Run:
    python server.py

Serves:
  - http://localhost:5000        : health_monitor_app.html
  - /api/auth/login              : POST (admin and patient)
  - /api/auth/register           : POST (patient signup)
  - /api/health/save             : POST (save health entry)
  - /api/health/records/<pid>    : GET  (patient history)
  - /api/admin/patients          : GET  (all patients, admin)

Socket.IO events (default namespace):
  - emit  'device_connect'  : { patientId, deviceId }
  - emit  'device_disconnect' : { patientId, deviceId }
  - receive 'sensor_data'   : { deviceId, patientId, readings, timestamp }
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import secrets
import threading
import time
from datetime import UTC, datetime
from functools import wraps

from flask import Flask, jsonify, request, send_from_directory, session
from flask_socketio import SocketIO, emit, join_room, leave_room
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

from modules.ai_predictor import AIPredictor
from modules.data_collector import DataCollector

predictor = AIPredictor()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "health_monitor.db")

app = Flask(__name__, static_folder=None)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    SQLALCHEMY_DATABASE_URI=os.environ.get(
        "DATABASE_URL", f"sqlite:///{DB_PATH}"
    ),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get(
        "SESSION_COOKIE_SECURE", "false"
    ).lower() == "true",
)

db = SQLAlchemy(app)

# The UI and API are served from the same origin.
# Do not enable wildcard CORS.
socketio = SocketIO(app, async_mode="threading")

ADMIN_USERNAME = os.environ.get(
    "ADMIN_USERNAME", "Healthcareadmin"
).strip()

ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")


# ============================================================
# DATABASE MODELS
# ============================================================

class Patient(db.Model):
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.String(16), unique=True, nullable=False
    )
    username = db.Column(
        db.String(80), unique=True, nullable=False
    )
    password_hash = db.Column(
        db.String(255), nullable=False
    )
    first_name = db.Column(
        db.String(80), nullable=False
    )
    last_name = db.Column(
        db.String(80), nullable=False
    )
    dob = db.Column(db.String(20))
    gender = db.Column(
        db.Integer, default=1
    )  # 0=Female, 1=Male
    phone = db.Column(db.String(20))
    created_at = db.Column(
        db.String(30),
        default=lambda: datetime.now(UTC).isoformat()
    )

    records = db.relationship(
        "HealthRecord",
        backref="patient",
        lazy=True
    )

    def to_dict(self):
        return {
            "patientId": self.patient_id,
            "username": self.username,
            "name": f"{self.first_name} {self.last_name}",
            "firstName": self.first_name,
            "lastName": self.last_name,
            "dob": self.dob,
            "gender": self.gender,
            "phone": self.phone,
            "createdAt": self.created_at,
        }


class HealthRecord(db.Model):
    __tablename__ = "health_records"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.String(16),
        db.ForeignKey("patients.patient_id"),
        nullable=False
    )
    timestamp = db.Column(
        db.String(30),
        default=lambda: datetime.now(UTC).isoformat()
    )
    data_json = db.Column(
        db.Text,
        nullable=False
    )  # JSON blob of vitals

    def to_dict(self):
        d = json.loads(self.data_json)
        d["timestamp"] = self.timestamp
        d["patient_id"] = self.patient_id
        return d


# ============================================================
# HELPERS
# ============================================================

def hash_password(password: str) -> str:
    """Hash passwords with Werkzeug's salted, adaptive password hash."""
    return generate_password_hash(password)


def verify_password(stored_hash: str, password: str) -> bool:
    """Verify current hashes and transparently upgrade legacy SHA-256 hashes."""
    if not stored_hash:
        return False

    if stored_hash.startswith(("pbkdf2:", "scrypt:")):
        return check_password_hash(stored_hash, password)

    # Older project snapshots used unsalted SHA-256.
    # Accept it once, then upgrade.
    legacy_hash = hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()

    return secrets.compare_digest(stored_hash, legacy_hash)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user"):
            return jsonify(
                error="Authentication required"
            ), 401

        return view(*args, **kwargs)

    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = session.get("user") or {}

        if user.get("role") != "admin":
            return jsonify(
                error="Administrator access required"
            ), 403

        return view(*args, **kwargs)

    return wrapped


def _next_patient_id() -> str:
    while True:
        patient_id = f"PT{secrets.token_hex(4).upper()}"

        if Patient.query.filter_by(
            patient_id=patient_id
        ).first() is None:
            return patient_id


def _validate_vitals(data: dict) -> list[str]:
    """Return list of validation error strings (empty = OK)."""

    errors = []

    ranges = {
        "age": (0, 120),
        "blood_pressure": (70, 180),
        "heart_rate": (40, 200),
        "blood_sugar": (60, 400),
        "bmi": (10, 60),
        "cholesterol": (100, 300),
        "hba1c": (4.0, 14.0),
        "creatinine": (0.5, 10.0),
        "exercise_hours": (0, 20),
        "stress_level": (1, 10),
        "sleep_hours": (3, 12),
    }

    for field, (lo, hi) in ranges.items():
        val = data.get(field)

        if val is not None:
            try:
                fv = float(val)

                if not math.isfinite(fv) or not (lo <= fv <= hi):
                    errors.append(
                        f"{field} value {val} is outside "
                        f"acceptable range [{lo}, {hi}]"
                    )

            except (TypeError, ValueError):
                errors.append(
                    f"{field} is not a valid number"
                )

    return errors
# ============================================================
# AUTHENTICATION ROUTES
# ============================================================

@app.route("/api/auth/login", methods=["POST"])
def login():

    body = request.get_json(
        force=True,
        silent=True
    ) or {}

    username = (body.get("username") or "").strip()
    password = body.get("password") or ""
    role = (body.get("role") or "patient").lower()

    if not username or not password:
        return jsonify(
            error="Username and password are required"
        ), 400

    # ADMIN LOGIN
    if role == "admin":

        if not ADMIN_PASSWORD:
            return jsonify(
                error=(
                    "Admin login is not configured. "
                    "Set ADMIN_PASSWORD."
                )
            ), 503

        if (
            username == ADMIN_USERNAME
            and secrets.compare_digest(
                password,
                ADMIN_PASSWORD
            )
        ):
            session.clear()

            session["user"] = {
                "username": ADMIN_USERNAME,
                "role": "admin"
            }

            return jsonify(
                user={
                    "username": ADMIN_USERNAME,
                    "name": "Healthcare Admin",
                    "role": "admin"
                }
            ), 200

        return jsonify(
            error="Invalid admin credentials"
        ), 401

    # PATIENT LOGIN
    patient = Patient.query.filter_by(
        username=username.lower()
    ).first()

    if (
        patient is None
        or not verify_password(
            patient.password_hash,
            password
        )
    ):
        return jsonify(
            error="Invalid username or password"
        ), 401

    # Upgrade legacy SHA-256 hashes after successful login.
    if not patient.password_hash.startswith(
        ("pbkdf2:", "scrypt:")
    ):
        patient.password_hash = hash_password(password)
        db.session.commit()

    session.clear()

    session["user"] = {
        "username": patient.username,
        "role": "patient",
        "patientId": patient.patient_id
    }

    return jsonify(
        user={
            **patient.to_dict(),
            "role": "patient"
        }
    ), 200


@app.route("/api/auth/register", methods=["POST"])
def register():

    body = request.get_json(
        force=True,
        silent=True
    ) or {}

    first_name = (
        body.get("firstName") or ""
    ).strip()

    last_name = (
        body.get("lastName") or ""
    ).strip()

    username = (
        body.get("username") or ""
    ).strip().lower()

    password = body.get("password") or ""
    dob = body.get("dob") or ""

    try:
        gender = int(body.get("gender") or 1)

    except (TypeError, ValueError):
        return jsonify(
            error="Gender must be 0 or 1"
        ), 400

    phone = (
        body.get("phone") or ""
    ).strip()

    if not first_name or not last_name:
        return jsonify(
            error="Full name is required"
        ), 400

    if not username or len(username) < 3:
        return jsonify(
            error="Username must be at least 3 characters"
        ), 400

    if not password or len(password) < 8:
        return jsonify(
            error="Password must be at least 8 characters"
        ), 400

    if gender not in (0, 1):
        return jsonify(
            error="Gender must be 0 or 1"
        ), 400

    if username == ADMIN_USERNAME.lower():
        return jsonify(
            error="Username not available"
        ), 409

    if Patient.query.filter_by(
        username=username
    ).first():
        return jsonify(
            error=(
                "Username already exists. "
                "Please choose another"
            )
        ), 409

    patient_id = _next_patient_id()

    new_patient = Patient(
        patient_id=patient_id,
        username=username,
        password_hash=hash_password(password),
        first_name=first_name,
        last_name=last_name,
        dob=dob,
        gender=gender,
        phone=phone,
    )

    db.session.add(new_patient)
    db.session.commit()

    return jsonify(
        message="Account created successfully",
        patientId=patient_id,
        user={
            **new_patient.to_dict(),
            "role": "patient"
        },
    ), 201


@app.route("/api/auth/reset_password", methods=["POST"])
def reset_password():

    body = request.get_json(
        force=True,
        silent=True
    ) or {}

    username = (
        body.get("username") or ""
    ).strip().lower()

    old_pass = body.get("oldPassword") or ""
    new_pass = body.get("newPassword") or ""

    if not username or not old_pass or not new_pass:
        return jsonify(
            error=(
                "Username, old password and "
                "new password are required"
            )
        ), 400

    if len(new_pass) < 8:
        return jsonify(
            error="New password must be at least 8 characters"
        ), 400

    patient = Patient.query.filter_by(
        username=username
    ).first()

    if (
        patient is None
        or not verify_password(
            patient.password_hash,
            old_pass
        )
    ):
        return jsonify(
            error="Invalid username or old password"
        ), 401

    patient.password_hash = hash_password(new_pass)
    db.session.commit()

    return jsonify(
        message=(
            "Password reset successfully. "
            "You can now log in."
        )
    ), 200


@app.route("/api/auth/logout", methods=["POST"])
@login_required
def logout():

    user = session.get("user") or {}

    # Disconnect all active Socket.IO sessions for this patient.
    if user.get("role") == "patient":

        patient_id = user.get("patientId")

        if patient_id:
            _disconnect_patient_sockets(patient_id)

    elif user.get("role") == "admin":

        _disconnect_admin_sockets()

    # Clear the current HTTP session.
    session.clear()

    return jsonify(
        message="Logged out"
    ), 200


# ============================================================
# HEALTH RECORD ROUTES
# ============================================================

@app.route("/api/health/save", methods=["POST"])
@login_required
def save_health():

    body = request.get_json(
        force=True,
        silent=True
    ) or {}

    user = session["user"]

    if user.get("role") != "patient":
        return jsonify(
            error="Patient account required"
        ), 403

    patient_id = user.get("patientId")

    requested_id = (
        body.get("patient_id")
        or body.get("patientId")
    )

    if requested_id and requested_id != patient_id:
        return jsonify(
            error="You can only save records to your own account"
        ), 403

    # Remove internal fields before storing.
    data = {
        k: v
        for k, v in body.items()
        if k not in (
            "_risks",
            "_hs",
            "patient_id",
            "patientId"
        )
    }

    if not data:
        return jsonify(
            error="At least one health measurement is required"
        ), 400

    # Validate sensor ranges.
    errs = _validate_vitals(data)

    if errs:
        return jsonify(
            error="Validation failed",
            details=errs
        ), 422

    record = HealthRecord(
        patient_id=patient_id,
        data_json=json.dumps(data)
    )

    db.session.add(record)
    db.session.commit()

    # Broadcast to admin Socket.IO room that a patient updated.
    socketio.emit(
        "patient_updated",
        {
            "patientId": patient_id,
            "timestamp": record.timestamp
        },
        room="admin_room"
    )

    return jsonify(
        message="Health record saved",
        recordId=record.id,
        timestamp=record.timestamp
    ), 200


@app.route(
    "/api/health/records/<patient_id>",
    methods=["GET"]
)
@login_required
def get_records(patient_id):

    user = session["user"]

    if (
        user.get("role") != "admin"
        and user.get("patientId") != patient_id
    ):
        return jsonify(
            error="You can only view your own records"
        ), 403

    records = (
        HealthRecord.query
        .filter_by(patient_id=patient_id)
        .order_by(HealthRecord.timestamp.asc())
        .all()
    )

    result = []

    for r in records:

        d = r.to_dict()

        try:
            p = DataCollector.from_dict(d)
            rep = predictor.predict(p)

            d["_risks"] = {
                "hd": rep.heart_disease_prob,
                "dm": rep.diabetes_prob,
                "st": rep.stroke_prob,
                "s6": rep.six_month_risk
            }

            d["_hs"] = rep.health_score
            d["_recommendations"] = rep.recommendations

        except Exception:  # noqa: BLE001
            app.logger.warning(
                "Prediction enrichment failed for a health record."
            )

        result.append(d)

    return jsonify(
        records=result
    ), 200


@app.route("/api/health/predict", methods=["POST"])
@login_required
def predict_health():

    body = request.get_json(
        force=True,
        silent=True
    ) or {}

    data = {
        k: v
        for k, v in body.items()
        if k not in (
            "_risks",
            "_hs",
            "patient_id",
            "patientId"
        )
    }

    if not data:
        return jsonify(
            error="At least one health measurement is required"
        ), 400

    errs = _validate_vitals(data)

    if errs:
        return jsonify(
            error="Validation failed",
            details=errs
        ), 422

    try:
        patient = DataCollector.from_dict(data)
        report = predictor.predict(patient)

        return jsonify(
            report=report.to_dict()
        ), 200

    except (TypeError, ValueError):
        return jsonify(
            error="Invalid health data"
        ), 422

    except Exception:
        app.logger.exception(
            "Prediction request failed"
        )

        return jsonify(
            error="Unable to generate a prediction"
        ), 500
# ============================================================
# ADMIN ROUTES
# ============================================================

@app.route("/api/admin/patients", methods=["GET"])
@admin_required
def admin_patients():

    patients = Patient.query.all()
    result = []

    for p in patients:

        recs = []

        for r in p.records:

            d = r.to_dict()

            try:
                p_data = DataCollector.from_dict(d)
                rep = predictor.predict(p_data)

                d["_risks"] = {
                    "hd": rep.heart_disease_prob,
                    "dm": rep.diabetes_prob,
                    "st": rep.stroke_prob,
                    "s6": rep.six_month_risk
                }

                d["_hs"] = rep.health_score
                d["_recommendations"] = rep.recommendations

            except Exception:  # noqa: BLE001
                app.logger.warning(
                    "Prediction enrichment failed for an admin health record."
                )

            recs.append(d)

        latest = recs[-1] if recs else None

        result.append({
            **p.to_dict(),
            "records": recs,
            "latest": latest,
        })

    return jsonify(
        patients=result
    ), 200


# ============================================================
# SERVE FRONTEND
# ============================================================

@app.route("/")
def index():
    return send_from_directory(
        BASE_DIR,
        "health_monitor_app.html"
    )


@app.route("/favicon.ico")
def favicon():
    return "", 204


# ============================================================
# IOT WEBSOCKET ENGINE
# ============================================================

# Device sensor profiles: realistic ranges per metric.
IOT_SENSOR_PROFILES = {

    "smartwatch": {
        "heart_rate": (55, 110, 0.5),
        "blood_pressure": (100, 155, 1.0),
        "sleep_hours": (5, 9, 0.2),
        "stress_level": (1, 9, 0.3),
        "exercise_hours": (0, 14, 0.5),
    },

    "smartring": {
        "heart_rate": (58, 105, 0.4),
        "blood_pressure": (100, 150, 0.8),
        "sleep_hours": (5, 9, 0.15),
        "stress_level": (1, 8, 0.25),
    },

    "cgm": {
        "blood_sugar": (70, 200, 2.0),
        "hba1c": (4.5, 8.5, 0.05),
    },

    "bpcuff": {
        "blood_pressure": (95, 165, 1.5),
        "heart_rate": (56, 105, 0.6),
    },

    "scalefit": {
        "bmi": (17, 38, 0.1),
    },

    "pacemaker": {
        "heart_rate": (60, 90, 0.2),
        "blood_pressure": (90, 140, 0.5),
    },
}


# ============================================================
# SOCKET SESSION TRACKING
# ============================================================

# Track: { patientId: { deviceId: last_readings } }
_live_data: dict[str, dict] = {}

# Track which rooms are active: set of patientId
_active_rooms: set[str] = set()

# Socket.IO sessions are tracked per patient so one tab closing
# does not terminate another tab's simulated device feed.
_socket_patient_sessions: dict[str, set[str]] = {}

_socket_sid_patients: dict[str, str] = {}

# Track active administrator Socket.IO sessions.
_socket_admin_sessions: set[str] = set()

_lock = threading.Lock()


def _disconnect_patient_sockets(patient_id: str) -> None:
    """Disconnect every active Socket.IO session belonging to a patient."""

    with _lock:
        socket_ids = list(
            _socket_patient_sessions.get(patient_id, set())
        )

    for sid in socket_ids:
        socketio.server.disconnect(
            sid,
            namespace="/"
        )


def _disconnect_admin_sockets() -> None:
    """Disconnect every active administrator Socket.IO session."""

    with _lock:
        socket_ids = list(_socket_admin_sessions)

    for sid in socket_ids:
        socketio.server.disconnect(
            sid,
            namespace="/"
        )


# ============================================================
# SENSOR GENERATION
# ============================================================

def _generate_reading(last_val, lo, hi, noise):
    """Random-walk sensor simulation that stays in valid range."""

    delta = random.gauss(0, noise)

    new_val = (
        last_val
        if last_val is not None
        else random.uniform(lo, hi)
    ) + delta

    return round(
        max(lo, min(hi, new_val)),
        1
    )


def _iot_background_thread():
    """Background thread. emits sensor_data events to active patient rooms."""

    print("[IoT] Background thread started.")

    while True:

        time.sleep(
            random.uniform(3, 5)
        )

        with _lock:
            # Copy nested device/readings dictionaries as well as
            # the outer map; the live state may change while this
            # worker generates readings.
            rooms_snapshot = copy.deepcopy(_live_data)

        for patient_id, devices in rooms_snapshot.items():

            with app.app_context():

                for device_id, device_data in devices.items():

                    profile = IOT_SENSOR_PROFILES.get(device_id)

                    if not profile:
                        continue

                    readings = {}

                    prev = device_data.get(
                        "readings",
                        {}
                    )

                    for metric, (lo, hi, noise) in profile.items():

                        readings[metric] = _generate_reading(
                            prev.get(metric),
                            lo,
                            hi,
                            noise
                        )

                    payload = {
                        "deviceId": device_id,
                        "patientId": patient_id,
                        "readings": readings,
                        "timestamp": datetime.now(UTC).isoformat(),
                        "is_valid": True,
                    }

                    # Validate before emitting.
                    errs = _validate_vitals(readings)

                    if errs:
                        payload["is_valid"] = False
                        payload["errors"] = errs

                    with _lock:

                        patient_devices = _live_data.get(
                            patient_id
                        )

                        if (
                            patient_devices is None
                            or device_id not in patient_devices
                        ):
                            continue

                        patient_devices[device_id]["readings"] = readings

                    socketio.emit(
                        "sensor_data",
                        payload,
                        room=f"pt_{patient_id}"
                    )
# ============================================================
# BACKGROUND THREAD
# ============================================================

# Start background thread once.
_iot_thread = threading.Thread(
    target=_iot_background_thread,
    daemon=True
)

_iot_thread.start()


# ============================================================
# SOCKET.IO EVENTS
# ============================================================

@socketio.on("connect")
def on_connect():

    user = session.get("user") or {}

    if not user:
        return False

    sid = request.sid

    if (
        user.get("role") == "patient"
        and user.get("patientId")
    ):

        patient_id = user["patientId"]

        with _lock:

            _socket_patient_sessions.setdefault(
                patient_id,
                set()
            ).add(sid)

            _socket_sid_patients[sid] = patient_id

    elif user.get("role") == "admin":

        with _lock:
            _socket_admin_sessions.add(sid)

    print(
        f"[WS] Authenticated client connected: {sid}"
    )


@socketio.on("disconnect")
def on_disconnect():

    sid = request.sid

    with _lock:

        # Remove administrator socket tracking.
        _socket_admin_sessions.discard(sid)

        patient_id = _socket_sid_patients.pop(
            sid,
            None
        )

        if patient_id:

            patient_sessions = (
                _socket_patient_sessions.get(patient_id)
            )

            if patient_sessions:

                patient_sessions.discard(sid)

                if not patient_sessions:

                    _socket_patient_sessions.pop(
                        patient_id,
                        None
                    )

                    _live_data.pop(
                        patient_id,
                        None
                    )

                    _active_rooms.discard(
                        patient_id
                    )

    print(
        f"[WS] Client disconnected: {sid}"
    )


@socketio.on("device_connect")
def on_device_connect(data):
    """Patient activates an IoT device."""

    user = session.get("user") or {}

    patient_id = user.get("patientId")

    device_id = (
        data or {}
    ).get("deviceId")

    if (
        user.get("role") != "patient"
        or not patient_id
        or device_id not in IOT_SENSOR_PROFILES
    ):
        return

    join_room(
        f"pt_{patient_id}"
    )

    with _lock:

        _active_rooms.add(patient_id)

        if patient_id not in _live_data:
            _live_data[patient_id] = {}

        _live_data[patient_id][device_id] = {
            "readings": {}
        }

    emit(
        "device_connected",
        {
            "deviceId": device_id,
            "patientId": patient_id
        }
    )

    print(
        f"[IoT] Device connected: {device_id} "
        f"for patient {patient_id}"
    )


@socketio.on("device_disconnect")
def on_device_disconnect(data):
    """Patient deactivates an IoT device."""

    user = session.get("user") or {}

    patient_id = user.get("patientId")

    device_id = (
        data or {}
    ).get("deviceId")

    if (
        user.get("role") != "patient"
        or not patient_id
        or device_id not in IOT_SENSOR_PROFILES
    ):
        return

    should_leave_room = False

    with _lock:

        if patient_id in _live_data:

            _live_data[patient_id].pop(
                device_id,
                None
            )

            if not _live_data[patient_id]:

                del _live_data[patient_id]

                _active_rooms.discard(
                    patient_id
                )

                should_leave_room = True

    if should_leave_room:

        leave_room(
            f"pt_{patient_id}"
        )

    emit(
        "device_disconnected",
        {
            "deviceId": device_id,
            "patientId": patient_id
        }
    )

    print(
        f"[IoT] Device disconnected: {device_id} "
        f"for patient {patient_id}"
    )


@socketio.on("join_admin")
def on_join_admin():
    """Only authenticated administrators can subscribe to patient updates."""

    user = session.get("user") or {}

    if user.get("role") != "admin":
        return

    join_room("admin_room")

    print(
        "[IoT] Admin joined admin_room"
    )


# ============================================================
# STARTUP
# ============================================================

if __name__ == "__main__":

    with app.app_context():

        db.create_all()

        print(
            "[DB] Database tables are ready."
        )

    if not ADMIN_PASSWORD:

        print(
            "[Auth] Admin login disabled. "
            "Set ADMIN_PASSWORD to enable it."
        )

    host = os.environ.get(
        "HOST",
        "127.0.0.1"
    )

    port = int(
        os.environ.get(
            "PORT",
            "5000"
        )
    )

    print(
        f"[Server] Starting on http://{host}:{port}"
    )

    socketio.run(
        app,
        host=host,
        port=port,
        debug=False,
        use_reloader=False
    )
