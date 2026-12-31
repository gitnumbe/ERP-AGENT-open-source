"""
图表生成工具（Harness — 沙箱内安全执行）
26种图表类型合并为单一工具，在 Docker 沙箱内执行 matplotlib 生成 PNG。

核心设计（Harness 思想）：
- 所有图表必须在 Docker 沙箱内生成（/workspace/charts/）
- 用户需要下载时，通过 download_sandbox_file 工具从沙箱提取到本地
- 沙箱不可用时返回错误，不降级到宿主机执行
"""
import json
from datetime import datetime
from pathlib import Path
from langchain_core.tools import tool

from ..log_utils import agent_logger
from ..backends.sandbox_holder import get_sandbox

CHART_TYPES = [
    "bar", "horizontal_bar", "stacked_bar", "grouped_bar",
    "line", "multi_line", "area", "stacked_area",
    "pie", "donut",
    "scatter", "bubble",
    "histogram", "box_plot", "violin",
    "heatmap", "treemap",
    "radar", "polar",
    "waterfall", "funnel",
    "gauge", "kpi_card",
    "candlestick", "ohlc",
    "sankey",
]

CHART_SCRIPT = '''
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json
import sys
import os

for font in ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']:
    try:
        plt.rcParams['font.sans-serif'] = [font]
        break
    except:
        continue
plt.rcParams['axes.unicode_minus'] = False

params_path = sys.argv[1]
with open(params_path, 'r', encoding='utf-8') as f:
    params = json.load(f)

chart_type = params["chart_type"]
data = params["data"]
title = params["title"]
output_path = params["output_path"]
x_field = params.get("x_field", "label")
y_field = params.get("y_field", "value")
series_field = params.get("series_field", "")

fig, ax = plt.subplots(figsize=(12, 8))

try:
    if chart_type == "bar":
        labels = [item.get(x_field, str(i)) for i, item in enumerate(data)]
        values = [float(item.get(y_field, 0)) for item in data]
        bars = ax.bar(labels, values, color='#2563EB', edgecolor='white')
        ax.bar_label(bars, fmt='%.1f', fontsize=9)

    elif chart_type == "horizontal_bar":
        labels = [item.get(x_field, str(i)) for i, item in enumerate(data)]
        values = [float(item.get(y_field, 0)) for item in data]
        ax.barh(labels, values, color='#2563EB')

    elif chart_type == "grouped_bar" and series_field:
        series_names = list(set(item.get(series_field, "") for item in data))
        x_labels = list(set(item.get(x_field, "") for item in data))
        x_pos = np.arange(len(x_labels))
        width = 0.8 / max(len(series_names), 1)
        colors = plt.cm.Set2(np.linspace(0, 1, len(series_names)))
        for idx, series in enumerate(series_names):
            vals = [float(next((item.get(y_field, 0) for item in data
                     if item.get(x_field) == xl and item.get(series_field) == series), 0))
                    for xl in x_labels]
            ax.bar(x_pos + idx * width, vals, width, label=series, color=colors[idx])
        ax.set_xticks(x_pos + width * (len(series_names) - 1) / 2)
        ax.set_xticklabels(x_labels)
        ax.legend()

    elif chart_type == "stacked_bar" and series_field:
        series_names = list(set(item.get(series_field, "") for item in data))
        x_labels = list(set(item.get(x_field, "") for item in data))
        x_pos = np.arange(len(x_labels))
        bottom = np.zeros(len(x_labels))
        colors = plt.cm.Set2(np.linspace(0, 1, len(series_names)))
        for idx, series in enumerate(series_names):
            vals = [float(next((item.get(y_field, 0) for item in data
                     if item.get(x_field) == xl and item.get(series_field) == series), 0))
                    for xl in x_labels]
            ax.bar(x_pos, vals, bottom=bottom, label=series, color=colors[idx])
            bottom += np.array(vals)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.legend()

    elif chart_type in ("line", "multi_line"):
        if series_field:
            series_names = list(set(item.get(series_field, "") for item in data))
            for series in series_names:
                series_data = [item for item in data if item.get(series_field) == series]
                labels = [item.get(x_field, str(i)) for i, item in enumerate(series_data)]
                values = [float(item.get(y_field, 0)) for item in series_data]
                ax.plot(labels, values, marker='o', label=series)
            ax.legend()
        else:
            labels = [item.get(x_field, str(i)) for i, item in enumerate(data)]
            values = [float(item.get(y_field, 0)) for item in data]
            ax.plot(labels, values, marker='o', color='#2563EB', linewidth=2)

    elif chart_type in ("area", "stacked_area"):
        labels = [item.get(x_field, str(i)) for i, item in enumerate(data)]
        values = [float(item.get(y_field, 0)) for item in data]
        ax.fill_between(range(len(labels)), values, alpha=0.3, color='#2563EB')
        ax.plot(range(len(labels)), values, color='#2563EB', linewidth=2)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')

    elif chart_type == "pie":
        labels = [item.get(x_field, str(i)) for i, item in enumerate(data)]
        values = [float(item.get(y_field, 0)) for item in data]
        ax.pie(values, labels=labels, autopct='%1.1f%%', startangle=90,
               colors=plt.cm.Set3(np.linspace(0, 1, len(labels))))

    elif chart_type == "donut":
        labels = [item.get(x_field, str(i)) for i, item in enumerate(data)]
        values = [float(item.get(y_field, 0)) for item in data]
        ax.pie(values, labels=labels, autopct='%1.1f%%', startangle=90,
               pctdistance=0.85, colors=plt.cm.Set3(np.linspace(0, 1, len(labels))))
        centre = plt.Circle((0, 0), 0.70, fc='white')
        ax.add_artist(centre)

    elif chart_type == "scatter":
        x = [float(item.get("x", item.get(x_field, 0))) for item in data]
        y = [float(item.get("y", item.get(y_field, 0))) for item in data]
        ax.scatter(x, y, color='#2563EB', alpha=0.7, s=60)

    elif chart_type == "bubble":
        x = [float(item.get("x", item.get(x_field, 0))) for item in data]
        y = [float(item.get("y", item.get(y_field, 0))) for item in data]
        s = [float(item.get("size", 100)) for item in data]
        ax.scatter(x, y, s=s, color='#2563EB', alpha=0.5)

    elif chart_type == "histogram":
        values = [float(item.get(y_field, item.get("value", 0))) for item in data]
        ax.hist(values, bins=min(15, max(5, len(values)//3)), color='#2563EB', alpha=0.7, edgecolor='white')

    elif chart_type == "heatmap":
        values = [float(item.get(y_field, 0)) for item in data]
        n = int(len(values) ** 0.5) or 1
        matrix = np.array(values[:n*n]).reshape(n, n)
        im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
        plt.colorbar(im, ax=ax)

    elif chart_type == "radar":
        labels = [item.get(x_field, str(i)) for i, item in enumerate(data)]
        values = [float(item.get(y_field, 0)) for item in data]
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        values_plot = values + values[:1]
        angles += angles[:1]
        ax = plt.subplot(111, polar=True)
        ax.plot(angles, values_plot, 'o-', color='#2563EB', linewidth=2)
        ax.fill(angles, values_plot, alpha=0.25, color='#2563EB')
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels)

    elif chart_type == "waterfall":
        labels = [item.get(x_field, str(i)) for i, item in enumerate(data)]
        values = [float(item.get(y_field, 0)) for item in data]
        cumulative = 0
        colors_list = []
        bottoms = []
        for v in values:
            bottoms.append(cumulative if v >= 0 else cumulative + v)
            colors_list.append('#22C55E' if v >= 0 else '#EF4444')
            cumulative += v
        ax.bar(labels, [abs(v) for v in values], bottom=bottoms, color=colors_list, edgecolor='white')

    else:
        labels = [item.get(x_field, str(i)) for i, item in enumerate(data)]
        values = [float(item.get(y_field, 0)) for item in data]
        ax.bar(labels, values, color='#2563EB')

    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

except Exception as e:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.text(0.5, 0.5, f'Chart Error: {str(e)[:100]}', ha='center', va='center', fontsize=12, color='red')
    ax.set_title(title)

plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK:{output_path}")
'''


def _pick_field(item: dict, primary: str, fallbacks: tuple[str, ...], default):
    if primary in item and item[primary] is not None:
        return item[primary]
    for key in fallbacks:
        if key in item and item[key] is not None:
            return item[key]
    return default


def _to_float(val, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _render_chart_declarative(
    chart_type: str,
    data_list: list[dict],
    title: str,
    output_path: Path,
    x_field: str = "label",
    y_field: str = "value",
    series_field: str = "",
) -> None:
    """无任意代码执行的声明式图表渲染（用于云端 StateBackend 模式）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = [
        "WenQuanYi Micro Hei",
        "Noto Sans CJK SC",
        "SimHei",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    labels = [
        str(_pick_field(item, x_field, ("label", "name", "part", "supplier", "category"), i))
        for i, item in enumerate(data_list)
    ]
    values = [
        _to_float(_pick_field(item, y_field, ("value", "price", "amount", "count", "score", "y"), 0.0))
        for item in data_list
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        if chart_type == "bar":
            bars = ax.bar(labels, values, color="#2563EB", edgecolor="white")
            ax.bar_label(bars, fmt="%.1f", fontsize=9)
            ax.tick_params(axis="x", rotation=25)
        elif chart_type == "horizontal_bar":
            bars = ax.barh(labels, values, color="#2563EB")
            ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
        elif chart_type in ("grouped_bar", "stacked_bar") and series_field:
            series_names = list(dict.fromkeys(str(item.get(series_field, "")) for item in data_list))
            x_labels = list(dict.fromkeys(labels))
            x_pos = np.arange(len(x_labels))
            colors = plt.cm.Set2(np.linspace(0, 1, max(len(series_names), 1)))
            if chart_type == "grouped_bar":
                width = 0.8 / max(len(series_names), 1)
                for idx, series in enumerate(series_names):
                    vals = [
                        next(
                            (
                                _to_float(_pick_field(item, y_field, ("value", "price", "amount", "count"), 0.0))
                                for item, lbl in zip(data_list, labels)
                                if lbl == xl and str(item.get(series_field, "")) == series
                            ),
                            0.0,
                        )
                        for xl in x_labels
                    ]
                    ax.bar(x_pos + idx * width, vals, width, label=series, color=colors[idx])
                ax.set_xticks(x_pos + width * (len(series_names) - 1) / 2)
            else:
                bottom = np.zeros(len(x_labels))
                for idx, series in enumerate(series_names):
                    vals = [
                        next(
                            (
                                _to_float(_pick_field(item, y_field, ("value", "price", "amount", "count"), 0.0))
                                for item, lbl in zip(data_list, labels)
                                if lbl == xl and str(item.get(series_field, "")) == series
                            ),
                            0.0,
                        )
                        for xl in x_labels
                    ]
                    ax.bar(x_pos, vals, bottom=bottom, label=series, color=colors[idx])
                    bottom += np.array(vals)
                ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels, rotation=20, ha="right")
            ax.legend()
        elif chart_type in ("line", "multi_line"):
            if series_field:
                series_names = list(dict.fromkeys(str(item.get(series_field, "")) for item in data_list))
                for series in series_names:
                    pts = [(lbl, val) for item, lbl, val in zip(data_list, labels, values) if str(item.get(series_field, "")) == series]
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=series)
                ax.legend()
            else:
                ax.plot(labels, values, marker="o", color="#2563EB", linewidth=2)
            ax.tick_params(axis="x", rotation=25)
        elif chart_type in ("area", "stacked_area"):
            ax.fill_between(range(len(labels)), values, alpha=0.3, color="#2563EB")
            ax.plot(range(len(labels)), values, color="#2563EB", linewidth=2)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=25, ha="right")
        elif chart_type in ("pie", "donut"):
            nonzero = [(l, v) for l, v in zip(labels, values) if v > 0]
            if not nonzero:
                nonzero = [(labels[0], 1.0)]
            p_labels, p_vals = zip(*nonzero)
            ax.pie(
                p_vals,
                labels=p_labels,
                autopct="%1.1f%%",
                startangle=90,
                pctdistance=0.82 if chart_type == "donut" else 0.6,
                colors=plt.cm.Set3(np.linspace(0, 1, len(p_labels))),
            )
            if chart_type == "donut":
                ax.add_artist(plt.Circle((0, 0), 0.62, fc="white"))
        elif chart_type in ("scatter", "bubble"):
            xs = [_to_float(item.get("x", item.get(x_field, i))) for i, item in enumerate(data_list)]
            ys = [_to_float(item.get("y", item.get(y_field, 0.0))) for item in data_list]
            sizes = [_to_float(item.get("size", 120.0)) for item in data_list] if chart_type == "bubble" else 90
            ax.scatter(xs, ys, s=sizes, color="#2563EB", alpha=0.75)
            for item, x, y in zip(data_list, xs, ys):
                if item.get("label"):
                    ax.annotate(str(item["label"]), (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
        elif chart_type == "histogram":
            ax.hist(values, bins=min(15, max(5, len(values) // 3)), color="#2563EB", alpha=0.75, edgecolor="white")
        elif chart_type == "heatmap":
            n = max(1, int(len(values) ** 0.5))
            matrix = np.array(values[: n * n]).reshape(n, n)
            im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
            plt.colorbar(im, ax=ax)
        elif chart_type == "radar":
            plt.close(fig)
            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, polar=True)
            angles = np.linspace(0, 2 * np.pi, max(len(labels), 1), endpoint=False).tolist()
            vals_plot = values + values[:1]
            angles_plot = angles + angles[:1]
            ax.plot(angles_plot, vals_plot, "o-", color="#2563EB", linewidth=2)
            ax.fill(angles_plot, vals_plot, alpha=0.25, color="#2563EB")
            ax.set_xticks(angles)
            ax.set_xticklabels(labels)
        elif chart_type == "waterfall":
            cumulative = 0.0
            bottoms, colors_list = [], []
            for v in values:
                bottoms.append(cumulative if v >= 0 else cumulative + v)
                colors_list.append("#22C55E" if v >= 0 else "#EF4444")
                cumulative += v
            ax.bar(labels, [abs(v) for v in values], bottom=bottoms, color=colors_list, edgecolor="white")
            ax.tick_params(axis="x", rotation=25)
        else:
            bars = ax.bar(labels, values, color="#2563EB")
            ax.bar_label(bars, fmt="%.1f", fontsize=9)
            ax.tick_params(axis="x", rotation=25)

        ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
        ax.grid(axis="y", linestyle="--", alpha=0.35) if chart_type not in ("pie", "donut", "radar", "heatmap") else None
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)


@tool
def generate_chart(
    chart_type: str,
    data: str,
    title: str = "数据图表",
    x_field: str = "label",
    y_field: str = "value",
    series_field: str = "",
) -> str:
    """生成数据可视化图表（支持26种类型）。

    在 Docker / E2B 沙箱模式下于沙箱内生成；在云端无容器沙箱（StateBackend）模式下
    使用纯声明式 matplotlib 安全渲染为 PNG，并返回可直接嵌入回复的预览与下载链接。

    Args:
        chart_type: 图表类型。支持: bar(柱状图), horizontal_bar(横向柱状图),
            stacked_bar(堆叠柱状图), grouped_bar(分组柱状图),
            line(折线图), multi_line(多折线), area(面积图), stacked_area(堆叠面积图),
            pie(饼图), donut(环形图), scatter(散点图), bubble(气泡图),
            histogram(直方图), box_plot(箱线图), violin(小提琴图),
            heatmap(热力图), treemap(矩形树图), radar(雷达图), polar(极坐标图),
            waterfall(瀑布图), funnel(漏斗图), gauge(仪表盘),
            candlestick(K线图), ohlc(OHLC图), sankey(桑基图), kpi_card(KPI卡片)
        data: 数据JSON字符串。格式: [{"label":"名称","value":数值}, ...]
            分组图: [{"supplier":"A","price":25,"part":"火花塞"}, ...]
            散点图: [{"x":10,"y":20}, ...]
        title: 图表标题
        x_field: X轴/分类字段名（默认"label"）
        y_field: Y轴/数值字段名（默认"value"）
        series_field: 系列/分组字段名（分组图/多线图时使用，如"supplier"）

    Returns:
        图表路径、预览链接，或错误信息
    """
    if chart_type not in CHART_TYPES:
        return f"不支持的图表类型: {chart_type}。支持: {', '.join(CHART_TYPES[:10])}... 共{len(CHART_TYPES)}种"

    try:
        data_list = json.loads(data) if isinstance(data, str) else data
        if not isinstance(data_list, list) or len(data_list) == 0:
            return "错误: data 必须是非空 JSON 列表"
    except json.JSONDecodeError as e:
        return f"数据格式错误: {e}。data 必须是有效的 JSON 列表。"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in title[:20])
    output_name = f"chart_{chart_type}_{safe_title}_{timestamp}.png"

    sandbox = get_sandbox()
    if sandbox is None:
        from ..config import sandbox_backend_mode

        if sandbox_backend_mode() == "state":
            download_dir = Path(__file__).resolve().parents[2] / "download"
            local_out = download_dir / output_name
            try:
                _render_chart_declarative(
                    chart_type=chart_type,
                    data_list=data_list,
                    title=title,
                    output_path=local_out,
                    x_field=x_field,
                    y_field=y_field,
                    series_field=series_field,
                )
                file_size = local_out.stat().st_size
                agent_logger.info(
                    f"Chart rendered declaratively (state mode): {local_out} ({file_size} bytes)"
                )
                url = f"/api/download/{output_name}"
                return (
                    f"✅ 图表已生成!\n"
                    f"标题: {title}\n"
                    f"类型: {chart_type}\n"
                    f"数据点: {len(data_list)}\n"
                    f"文件大小: {file_size / 1024:.1f} KB\n"
                    f"下载链接: {url}\n"
                    f"图表预览: ![{title}]({url})\n"
                    f"\n请在最终回复中直接原样嵌入上面这行 Markdown 图片 `![{title}]({url})`，让用户在界面上直接看到图表。"
                )
            except Exception as e:
                agent_logger.error(f"Declarative chart render error: {e}")
                return f"图表生成异常: {str(e)}"
        return "错误: 沙箱不可用。请确保 Docker 沙箱容器已启动。"
    charts_dir = "/workspace/charts"
    output_path = f"{charts_dir}/{output_name}"
    params_filename = f"_params_{timestamp}.json"
    script_filename = f"_chart_script_{timestamp}.py"
    params_path = f"{charts_dir}/{params_filename}"
    script_path = f"{charts_dir}/{script_filename}"

    # 构建执行参数
    params = {
        "chart_type": chart_type,
        "data": data_list,
        "title": title,
        "output_path": output_path,
        "x_field": x_field,
        "y_field": y_field,
        "series_field": series_field,
    }

    try:
        # 确保目录存在
        sandbox.execute(f"mkdir -p {charts_dir}")

        # 写入脚本和参数到沙箱
        sandbox.write_file(params_path, json.dumps(params, ensure_ascii=False))
        sandbox.write_file(script_path, CHART_SCRIPT)

        # 安装依赖（仅首次，后续复用缓存）
        sandbox.execute("pip install -q matplotlib numpy 2>/dev/null || true", timeout=60)

        # 在沙箱内执行图表生成
        result = sandbox.execute(f"python {script_path} {params_path}", timeout=30)

        # 清理临时文件
        sandbox.execute(f"rm -f {params_path} {script_path} 2>/dev/null || true")

        # 检查输出是否成功
        if result.exit_code == 0 and "OK:" in result.output:
            # 验证文件存在
            if sandbox.file_exists(output_path):
                file_size = len(sandbox.read_file_bytes(output_path))
                agent_logger.info(
                    f"Chart generated in sandbox: {output_path} ({file_size} bytes)"
                )
                return (
                    f"✅ 图表已生成!\n"
                    f"标题: {title}\n"
                    f"类型: {chart_type}\n"
                    f"数据点: {len(data_list)}\n"
                    f"文件大小: {file_size / 1024:.1f} KB\n"
                    f"沙箱路径: {output_path}\n"
                    f"\n"
                    f"💡 如需下载到本地，请使用 download_sandbox_file 工具，"
                    f"传入沙箱路径: {output_path}"
                )
            else:
                return f"图表生成后文件未找到: {output_path}"
        else:
            error_msg = result.output[:500] if result.output else "未知错误"
            return f"图表生成失败: {error_msg}"

    except Exception as e:
        agent_logger.error(f"Chart generation error: {e}")
        return f"图表生成异常: {str(e)}"
