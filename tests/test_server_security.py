"""Authorization and password-storage tests for the Flask API."""

import os
import time
import unittest

# Isolate the test server from any local database or credentials.
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["SECRET_KEY"] = "test-only-session-key-not-for-use"
os.environ["ADMIN_USERNAME"] = "TestAdmin"
os.environ["ADMIN_PASSWORD"] = "test-only-admin-password"

try:
    from server import (
        HealthRecord,
        Patient,
        _live_data,
        _socket_admin_sessions,
        _socket_patient_sessions,
        app,
        db,
        socketio,
    )
except ModuleNotFoundError as exc:
    if exc.name in {
        "flask",
        "flask_sqlalchemy",
        "flask_socketio",
        "werkzeug",
    }:
        raise unittest.SkipTest(
            "Install requirements.txt to run Flask API tests"
        )
    raise


def _live_data_for_test():
    return _live_data


class ServerSecurityTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        app.config.update(
            TESTING=True,
            SQLALCHEMY_DATABASE_URI="sqlite://",
            SECRET_KEY="test-only-session-key-not-for-use",
        )

        cls.app_context = app.app_context()
        cls.app_context.push()
        db.create_all()

    @classmethod
    def tearDownClass(cls):
        db.session.remove()
        db.drop_all()
        cls.app_context.pop()

    def setUp(self):
        db.session.query(HealthRecord).delete()
        db.session.query(Patient).delete()
        db.session.commit()

        self.client = app.test_client()

    def register_patient(self, username="patient-one"):
        response = self.client.post(
            "/api/auth/register",
            json={
                "firstName": "Test",
                "lastName": "Patient",
                "username": username,
                "password": "patient-password-123",
                "gender": 1,
            },
        )

        self.assertEqual(response.status_code, 201)

        return response.get_json()["patientId"]

    def test_patient_password_is_not_stored_as_plain_text(self):
        self.register_patient()

        patient = Patient.query.filter_by(
            username="patient-one"
        ).one()

        self.assertNotEqual(
            patient.password_hash,
            "patient-password-123",
        )

        self.assertTrue(
            patient.password_hash.startswith(
                ("scrypt:", "pbkdf2:")
            )
        )

    def test_patient_must_be_signed_in_to_read_records(self):
        patient_id = self.register_patient()

        response = self.client.get(
            f"/api/health/records/{patient_id}"
        )

        self.assertEqual(response.status_code, 401)

    def test_patient_cannot_read_or_write_another_patients_records(self):
        own_id = self.register_patient("patient-one")
        other_id = self.register_patient("patient-two")

        login = self.client.post(
            "/api/auth/login",
            json={
                "username": "patient-one",
                "password": "patient-password-123",
                "role": "patient",
            },
        )

        self.assertEqual(login.status_code, 200)

        read_other = self.client.get(
            f"/api/health/records/{other_id}"
        )

        self.assertEqual(read_other.status_code, 403)

        write_other = self.client.post(
            "/api/health/save",
            json={
                "patient_id": other_id,
                "age": 42,
                "blood_pressure": 120,
            },
        )

        self.assertEqual(write_other.status_code, 403)

        write_own = self.client.post(
            "/api/health/save",
            json={
                "patient_id": own_id,
                "age": 42,
                "blood_pressure": 120,
            },
        )

        self.assertEqual(write_own.status_code, 200)

    def test_patient_cannot_access_administrator_patient_list(self):
        self.register_patient()

        self.client.post(
            "/api/auth/login",
            json={
                "username": "patient-one",
                "password": "patient-password-123",
                "role": "patient",
            },
        )

        response = self.client.get("/api/admin/patients")

        self.assertEqual(response.status_code, 403)

    def test_empty_or_non_finite_health_data_is_rejected(self):
        self.register_patient()

        self.client.post(
            "/api/auth/login",
            json={
                "username": "patient-one",
                "password": "patient-password-123",
                "role": "patient",
            },
        )

        empty_response = self.client.post(
            "/api/health/predict",
            json={},
        )

        self.assertEqual(empty_response.status_code, 400)

        invalid_response = self.client.post(
            "/api/health/predict",
            json={"bmi": "NaN"},
        )

        self.assertEqual(invalid_response.status_code, 422)

    def test_admin_can_access_patient_list_after_login(self):
        response = self.client.get("/api/admin/patients")

        self.assertEqual(response.status_code, 403)

        login = self.client.post(
            "/api/auth/login",
            json={
                "username": "TestAdmin",
                "password": "test-only-admin-password",
                "role": "admin",
            },
        )

        self.assertEqual(login.status_code, 200)

        response = self.client.get("/api/admin/patients")

        self.assertEqual(response.status_code, 200)

    def test_server_does_not_serve_source_files(self):
        response = self.client.get("/server.py")

        self.assertEqual(response.status_code, 404)

    def test_authenticated_socket_receives_simulated_readings(self):
        self.register_patient()

        self.client.post(
            "/api/auth/login",
            json={
                "username": "patient-one",
                "password": "patient-password-123",
                "role": "patient",
            },
        )

        socket_client = socketio.test_client(
            app,
            flask_test_client=self.client,
        )

        self.assertTrue(socket_client.is_connected())

        socket_client.emit(
            "device_connect",
            {"deviceId": "smartwatch"},
        )

        initial_events = socket_client.get_received()

        self.assertTrue(
            any(
                event["name"] == "device_connected"
                for event in initial_events
            )
        )

        time.sleep(6)

        readings = socket_client.get_received()

        self.assertTrue(
            any(
                event["name"] == "sensor_data"
                for event in readings
            )
        )

        socket_client.disconnect()

    def test_patient_feed_survives_until_last_socket_session_disconnects(self):
        patient_id = self.register_patient()

        clients = [
            app.test_client(),
            app.test_client(),
        ]

        sockets = []

        for client in clients:
            login = client.post(
                "/api/auth/login",
                json={
                    "username": "patient-one",
                    "password": "patient-password-123",
                    "role": "patient",
                },
            )

            self.assertEqual(login.status_code, 200)

            socket_client = socketio.test_client(
                app,
                flask_test_client=client,
            )

            self.assertTrue(socket_client.is_connected())

            sockets.append(socket_client)

        sockets[0].emit(
            "device_connect",
            {"deviceId": "smartwatch"},
        )

        self.assertIn(
            patient_id,
            _live_data_for_test(),
        )

        sockets[0].disconnect()

        # The second tab remains authenticated.
        # Its patient's feed must remain active.
        self.assertIn(
            patient_id,
            _live_data_for_test(),
        )

        sockets[1].emit(
            "device_connect",
            {"deviceId": "smartwatch"},
        )

        self.assertTrue(
            any(
                event["name"] == "device_connected"
                for event in sockets[1].get_received()
            )
        )

        sockets[1].disconnect()

        self.assertNotIn(
            patient_id,
            _live_data_for_test(),
        )
    def test_admin_socket_cannot_activate_patient_device(self):
        self.register_patient()

        admin_client = app.test_client()

        login = admin_client.post(
            "/api/auth/login",
            json={
                "username": "TestAdmin",
                "password": "test-only-admin-password",
                "role": "admin",
            },
        )

        self.assertEqual(login.status_code, 200)

        socket_client = socketio.test_client(
            app,
            flask_test_client=admin_client,
        )

        self.assertTrue(socket_client.is_connected())

        socket_client.emit(
            "device_connect",
            {"deviceId": "smartwatch"},
        )

        events = socket_client.get_received()

        self.assertFalse(
            any(
                event["name"] == "device_connected"
                for event in events
            )
        )

        socket_client.disconnect()

    def test_patient_socket_cannot_activate_device_after_logout(self):
        patient_id = self.register_patient()

        login = self.client.post(
            "/api/auth/login",
            json={
                "username": "patient-one",
                "password": "patient-password-123",
                "role": "patient",
            },
        )

        self.assertEqual(login.status_code, 200)

        socket_client = socketio.test_client(
            app,
            flask_test_client=self.client,
        )

        self.assertTrue(socket_client.is_connected())

        # Activate the device before logout.
        socket_client.emit(
            "device_connect",
            {"deviceId": "smartwatch"},
        )

        self.assertIn(
            patient_id,
            _live_data_for_test(),
        )

        # Log out through the HTTP endpoint.
        logout = self.client.post("/api/auth/logout")

        self.assertEqual(logout.status_code, 200)

        # Logout must disconnect the active Socket.IO connection.
        self.assertFalse(socket_client.is_connected())

        # The patient's simulated live data must be removed.
        self.assertNotIn(
            patient_id,
            _live_data_for_test(),
        )

        # The patient's socket tracking must also be removed.
        self.assertNotIn(
            patient_id,
            _socket_patient_sessions,
        )

    def test_admin_logout_disconnects_all_admin_socket_sessions(self):
        admin_clients = [
            app.test_client(),
            app.test_client(),
        ]

        sockets = []

        for client in admin_clients:
            login = client.post(
                "/api/auth/login",
                json={
                    "username": "TestAdmin",
                    "password": "test-only-admin-password",
                    "role": "admin",
                },
            )

            self.assertEqual(login.status_code, 200)

            socket_client = socketio.test_client(
                app,
                flask_test_client=client,
            )

            self.assertTrue(socket_client.is_connected())

            socket_client.emit("join_admin")

            sockets.append(socket_client)

        self.assertEqual(len(_socket_admin_sessions), 2)

        # Logout from the first administrator HTTP session.
        logout = admin_clients[0].post("/api/auth/logout")

        self.assertEqual(logout.status_code, 200)

        # The logout action revokes every tracked administrator socket.
        for socket_client in sockets:
            self.assertFalse(socket_client.is_connected())

        self.assertEqual(_socket_admin_sessions, set())
    def test_one_socket_disconnect_does_not_clear_another_patient_session(self):
        patient_id = self.register_patient()

        self.client.post(
            "/api/auth/login",
            json={
                "username": "patient-one",
                "password": "patient-password-123",
                "role": "patient",
            },
        )

        first_socket = socketio.test_client(
            app,
            flask_test_client=self.client,
        )

        second_socket = socketio.test_client(
            app,
            flask_test_client=self.client,
        )

        self.assertTrue(first_socket.is_connected())
        self.assertTrue(second_socket.is_connected())

        first_socket.emit(
            "device_connect",
            {"deviceId": "smartwatch"},
        )

        self.assertIn(patient_id, _live_data)

        self.assertEqual(
            len(_socket_patient_sessions[patient_id]),
            2,
        )

        first_socket.disconnect()

        self.assertIn(patient_id, _live_data)

        self.assertEqual(
            len(_socket_patient_sessions[patient_id]),
            1,
        )

        self.assertTrue(second_socket.is_connected())

        second_socket.disconnect()

        self.assertNotIn(patient_id, _live_data)

        self.assertNotIn(
            patient_id,
            _socket_patient_sessions,
        )


if __name__ == "__main__":
    unittest.main()