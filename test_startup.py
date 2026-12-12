from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.cpu import check_startup as startup


class StartupTest(unittest.TestCase):
    @patch.object(startup, "properties")
    def test_shared_table_has_to_run_before_each_reader(self, properties):
        deps = {"Requires": "app.slice table.service", "After": "table.service basic.target"}
        done = {"Type": "oneshot", "RemainAfterExit": "yes", "ActiveState": "active",
                "SubState": "exited", "Result": "success", "NeedDaemonReload": "no"}
        properties.side_effect = [deps, done]
        startup.check_table("cpu.service", "table.service")
        for missing in ("After", "Requires"):
            properties.side_effect = [{**deps, missing: "other-table.service"}, done]
            with self.subTest(missing=missing), self.assertRaises(RuntimeError):
                startup.check_table("cpu.service", "table.service")
        properties.side_effect = [deps, {**done, "Result": "timeout"}]
        with self.assertRaises(RuntimeError):
            startup.check_table("cpu.service", "table.service")

    @patch.object(startup.http.client, "HTTPConnection")
    def test_probe_rejects_open_or_wrong_worker(self, connect):
        conn = connect.return_value
        for status, identity in ((200, "reader-1"), (401, None), (401, "reader-2")):
            conn.getresponse.return_value = SimpleNamespace(status=status, getheader=lambda _: identity)
            with self.assertRaises(RuntimeError):
                startup.listener(18104, "reader-1")
        conn.getresponse.return_value = SimpleNamespace(status=401, getheader=lambda _: "reader-1")
        startup.listener(18104, "reader-1")
        connect.assert_called_with("127.0.0.1", 18104, timeout=5)
        conn.request.assert_called_with("POST", "/internal/pcc-ram", body=b"")
        self.assertEqual(conn.close.call_count, 4)

    @patch.object(startup, "properties")
    def test_currently_running_does_not_imply_persistent(self, properties):
        state = dict(UnitFileState="enabled", ActiveState="active", SubState="running",
                     WantedBy="default.target", NeedDaemonReload="no", Restart="on-failure",
                     StartLimitIntervalUSec="0")
        for key, value in (("UnitFileState", "enabled-runtime"), ("WantedBy", "other.target"),
                           ("ActiveState", "activating"), ("Restart", "no"),
                           ("StartLimitIntervalUSec", "10s"), ("NeedDaemonReload", "yes")):
            properties.return_value = {**state, key: value}
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                startup.check("sample.service")
