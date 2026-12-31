"""单元测试：云端 StateBackend 模式下纯声明式 matplotlib 图表渲染。"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agent.tools.chart_generator import generate_chart


class ChartGeneratorStateModeTests(unittest.TestCase):
    def test_state_mode_renders_valid_png_and_markdown_preview(self):
        download_dir = Path(__file__).resolve().parents[1] / "download"
        created_path: Path | None = None
        try:
            with (
                patch("src.agent.tools.chart_generator.get_sandbox", return_value=None),
                patch.dict("os.environ", {"SANDBOX_BACKEND": "state"}),
            ):
                payload = json.dumps(
                    [
                        {"label": "A级", "value": 3},
                        {"label": "B级", "value": 2},
                        {"label": "C级", "value": 1},
                    ],
                    ensure_ascii=False,
                )
                out = generate_chart.invoke(
                    {
                        "chart_type": "pie",
                        "data": payload,
                        "title": "供应商信用评级分布",
                    }
                )
            self.assertIn("图表已生成", out)
            match = re.search(r"/api/download/([^\s\)]+\.png)", out)
            self.assertIsNotNone(match, out)
            created_path = download_dir / match.group(1)
            self.assertTrue(created_path.exists())
            header = created_path.read_bytes()[:8]
            self.assertEqual(header, b"\x89PNG\r\n\x1a\n")
        finally:
            if created_path and created_path.exists():
                created_path.unlink()


if __name__ == "__main__":
    unittest.main()
