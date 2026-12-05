import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from mars_recovery.__main__ import main, probe, return_route, wifi_state


class RecoveryTest(unittest.TestCase):
    def route(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            path.write_text("t,x,y,yaw,odo_ok,inliers,state\n" + rows, encoding="utf-8")
            return return_route(str(path))

    def test_reverse_studio_trajectory(self):
        points = self.route("1,0,0,0,0,0,idle\n2,1,0,0,1,20,exploring\n3,1,2,0,1,20,exploring\n")
        self.assertEqual(points, [[1, 2], [1, 0], [0, 0]])

    def test_reject_lost_odometry(self):
        with self.assertRaisesRegex(ValueError, "odometry failure"):
            self.route("1,0,0,0,0,0,idle\n2,1,0,0,0,0,exploring\n")

    @patch("mars_recovery.__main__.http.client.HTTPSConnection")
    def test_health_requires_expected_status_and_payload(self, connect):
        connection = connect.return_value
        response = connection.getresponse.return_value
        url = urlsplit("https://base.example/healthz")
        response.status = 200
        response.read.return_value = b'{"status":"ok"}'
        self.assertTrue(probe(url, 3)[0])
        response.status = 302
        self.assertFalse(probe(url, 3)[0])
        self.assertEqual(connection.close.call_count, 2)

    @patch("mars_recovery.__main__.subprocess.run")
    def test_wifi_reads_managed_link(self, run):
        run.return_value.returncode = 0
        run.return_value.stdout = b"Connected to 00:00:00:00:00:00"
        self.assertEqual(wifi_state("wlan0"), "associated")
        self.assertEqual(run.call_args[0][0], ["iw", "dev", "wlan0", "link"])

    @patch("mars_recovery.__main__.wifi_state", return_value="associated")
    @patch("mars_recovery.__main__.emit")
    @patch("sys.argv", ["mars_recovery"])
    def test_missing_evidence_holds(self, emit, wifi_state_mock):
        self.assertEqual(main(), 2)
        self.assertEqual(emit.call_args[0], ("hold",))
