"""Regression checks for the browser-to-server integration points."""
from pathlib import Path
import re
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML = (PROJECT_ROOT / "health_monitor_app.html").read_text(encoding="utf-8")


class FrontendContractTests(unittest.TestCase):
    def test_patient_page_waits_for_async_data_refresh(self):
        match = re.search(
            r"window\.showPatientPage\s*=\s*async function\(name\)\s*\{(?P<body>.*?)\n\};",
            HTML,
            re.DOTALL,
        )
        self.assertIsNotNone(match, "Patient page dispatcher must be async")
        body = match.group("body")
        self.assertEqual(
            len(re.findall(r"ptNavMap\[name\]\(\)", body)),
            1,
            "Each page refresh should run once",
        )
        self.assertRegex(body, r"await\s+ptNavMap\[name\]\(\)")

    def test_what_if_page_loads_the_latest_saved_patient_record(self):
        match = re.search(
            r"async function refreshWhatIfPage\(\)\s*\{(?P<body>.*?)\n\}",
            HTML,
            re.DOTALL,
        )
        self.assertIsNotNone(match, "What-If page refresh function must exist")
        body = match.group("body")
        self.assertRegex(body, r"await\s+API\.getLatest\(currentUser\.patientId\)")
        self.assertRegex(body, r"wiBaseRecord\s*=\s*\{\.\.\.rec\}")
        self.assertRegex(body, r"if\s*\(!rec\)")

    def test_device_activation_registers_with_socket_server(self):
        match = re.search(
            r"async function toggleDevice\(devId\)\s*\{(?P<body>.*?)\n\}\s*\n\s*function syncDevice",
            HTML,
            re.DOTALL,
        )
        self.assertIsNotNone(match, "Final device toggle implementation not found")
        body = match.group("body")
        self.assertRegex(body, r"emit\(['\"]device_connect['\"]")
        self.assertRegex(body, r"emit\(['\"]device_disconnect['\"]")

    def test_iot_functions_have_one_definition(self):
        function_names = (
            "toggleDevice",
            "updateMetricCells",
            "syncDevice",
            "syncAllDevices",
            "buildSyncSummary",
            "updateNavBadge",
            "renderIotDashWidget",
            "updateSyncAllButton",
        )
        for name in function_names:
            with self.subTest(function=name):
                self.assertEqual(
                    len(re.findall(rf"function {name}\s*\(", HTML)),
                    1,
                    f"{name} should have one implementation",
                )

    def test_iot_dashboard_uses_an_existing_container(self):
        self.assertIn('id="pt-dash-content"', HTML)
        self.assertIn("document.getElementById('pt-dash-content')", HTML)
        self.assertNotIn("iot-dash-live-widget", HTML)

    def test_iot_banner_uses_the_existing_element_id(self):
        self.assertIn('id="entry-iot-banner-text"', HTML)
        self.assertNotIn("entry-iot-text", HTML)

    def test_global_sync_status_is_not_rendered(self):
        self.assertNotIn("sync-all-status", HTML)
        self.assertNotIn("statusEl", HTML)

    def test_device_risk_style_uses_current_device_metadata(self):
        self.assertIn("dev.pacemakerCard", HTML)
        self.assertNotIn("dev.type", HTML)


if __name__ == "__main__":
    unittest.main()
