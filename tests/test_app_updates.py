import sys
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gradio"))

import app_updates


class AppUpdateTests(unittest.TestCase):
    def test_release_without_installer_does_not_offer_update(self):
        release = {
            "tag_name": "v2.3.0",
            "assets": [],
        }
        with patch.object(app_updates, "_latest_release", return_value=release):
            status, available = app_updates.check_for_updates()

        self.assertFalse(available)
        self.assertIn("setup file is missing", status)

    def test_newer_release_with_setup_offers_update(self):
        release = {
            "tag_name": "v2.3.0",
            "assets": [{"name": app_updates.INSTALLER_NAME}],
        }
        with patch.object(app_updates, "_latest_release", return_value=release):
            status, available = app_updates.check_for_updates()

        self.assertTrue(available)
        self.assertIn("v2.3.0 is available", status)

    def test_current_release_does_not_offer_update(self):
        release = {
            "tag_name": f"v{app_updates.APP_VERSION}",
            "assets": [{"name": app_updates.INSTALLER_NAME}],
        }
        with patch.object(app_updates, "_latest_release", return_value=release):
            status, available = app_updates.check_for_updates()

        self.assertFalse(available)
        self.assertIn("is up to date", status)

    def test_no_release_is_reported_without_failing(self):
        with patch.object(app_updates, "_latest_release", return_value=None):
            status, available = app_updates.check_for_updates()

        self.assertFalse(available)
        self.assertIn("No app releases are published yet", status)

    def test_installer_download_rejects_unexpected_url(self):
        release = (
            "v2.3.0",
            {
                "browser_download_url": "https://example.com/setup.exe",
                "size": 100,
            },
        )
        with patch.object(app_updates, "_release_update", return_value=(release, "")):
            status = app_updates.install_latest_update()

        self.assertIn("not the expected GitHub asset", status)


if __name__ == "__main__":
    unittest.main()
