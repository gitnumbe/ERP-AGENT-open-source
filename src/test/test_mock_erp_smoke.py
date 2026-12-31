"""不启动 compose 时，也能用 fixture 数据跑通零件查询和下单审批脚本。"""
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path

from deploy.mock_erp import MockERPServer

ROOT = Path(__file__).resolve().parents[2]


class MockERPSmokeTests(unittest.TestCase):
    def test_scripted_part_query_and_approval(self):
        server = MockERPServer("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        env = os.environ.copy()
        env["MOCK_ERP_URL"] = server.url
        env["SMOKE_REQUIRE_BACKEND"] = "0"
        try:
            completed = subprocess.run(
                [sys.executable, "scripts/smoke_procurement.py"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        finally:
            server.shutdown()
        self.assertEqual(
            completed.returncode,
            0,
            completed.stdout + "\n" + completed.stderr,
        )
        self.assertIn("SMOKE OK", completed.stdout)
        self.assertIn("decision=approve", completed.stdout)

    def test_full_mock_erp_demo_seed_and_endpoints(self):
        server = MockERPServer("127.0.0.1", 0, demo_seed=True)
        try:
            sup_b = server.call("GET", "/api/suppliers/page", params={"creditRating": "B", "size": 20})
            self.assertEqual(sup_b["code"], 200)
            self.assertEqual(sup_b["data"]["total"], 2)

            parts_201 = server.call("GET", "/api/parts/supplier/201")
            self.assertEqual(parts_201["code"], 200)
            self.assertGreaterEqual(len(parts_201["data"]), 2)

            inv_check = server.call("GET", "/api/inventory/check")
            self.assertEqual(inv_check["code"], 200)
            self.assertEqual(inv_check["data"]["totalSku"], 12)
            self.assertEqual(inv_check["data"]["warningCount"], 3)

            warnings = server.call("GET", "/api/inventory/warning")
            self.assertEqual(len(warnings["data"]), 3)

            stats = server.call("GET", "/api/orders/statistics")
            self.assertEqual(stats["code"], 200)
            self.assertEqual(stats["data"]["totalOrders"], 8)
            self.assertGreater(stats["data"]["totalAmount"], 0)
            self.assertTrue(stats["data"]["supplierSpend"])

            details = server.call("GET", "/api/orders/search-details", params={"partName": "制动片"})
            self.assertEqual(details["code"], 200)
            self.assertGreaterEqual(len(details["data"]), 2)
        finally:
            server.httpd.server_close()


if __name__ == "__main__":
    unittest.main()
