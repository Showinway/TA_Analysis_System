"""图表数据与图片导出规则（范围表 28、40），沿用旧平台 `ui_components.py`。

数据文本与文件名规则逐字沿用旧平台：单元格用 15 位有效数字、非有限值留空、
带 BOM、CRLF 行尾；单个热图写成 `y\\x` 宽表，其余按 `series,x,y[,z]` 长表。
PNG 按旧平台 `toImageButtonOptions` 的规则放大 3 倍，SVG 为 1 倍。
"""
from __future__ import annotations

import csv
import io
import re

import numpy as np


def export_cell(value) -> str:
    if value is None:
        return ""
    try:
        if not np.isfinite(value):
            return ""
        return f"{float(value):.15g}"
    except (TypeError, ValueError):
        return str(value)


def plot_data_text(series, delimiter: str = ",") -> str:
    """序列化图表数据；`series` 每项是 `{"name", "x", "y"}`，热图多一个 `"z"`。

    `z` 的形状是 `(len(y), len(x))`。没有 x/y 的项跳过，空项跳过。
    """
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter=delimiter, lineterminator="\r\n")
    items = [item for item in series
             if item.get("x") is not None and item.get("y") is not None]
    heatmaps = [item for item in items if item.get("z") is not None]
    if len(items) == 1 and heatmaps:
        item = heatmaps[0]
        x = list(item["x"])
        y = list(item["y"])
        z = np.asarray(item["z"], dtype=float)
        writer.writerow(["y\\x", *(export_cell(value) for value in x)])
        for axis_value, row in zip(y, z):
            writer.writerow([export_cell(axis_value), *(export_cell(value) for value in row)])
    else:
        writer.writerow(["series", "x", "y", "z"] if heatmaps else ["series", "x", "y"])
        for index, item in enumerate(items, start=1):
            name = item.get("name") or f"series_{index}"
            if item.get("z") is not None:
                z = np.asarray(item["z"], dtype=float)
                for row_index, y_value in enumerate(item["y"]):
                    for column_index, x_value in enumerate(item["x"]):
                        writer.writerow([name, export_cell(x_value), export_cell(y_value),
                                         export_cell(z[row_index, column_index])])
                continue
            for x_value, y_value in zip(item["x"], item["y"]):
                row = [name, export_cell(x_value), export_cell(y_value)]
                writer.writerow([*row, ""] if heatmaps else row)
    return "\ufeff" + output.getvalue()


def plot_export_filename(source_name, suffix: str, extension: str) -> str:
    """来源文件名词干在前、英文后缀在后；多个来源去重后用 `_vs_` 连接。"""
    def safe(value: str) -> str:
        return re.sub(r"_+", "_", re.sub(r'[\s<>:"/\\|?*\x00-\x1f]+', "_", value)).strip(" ._-")

    source_names = (list(source_name) if isinstance(source_name, (list, tuple))
                    else [source_name])
    stems: list[str] = []
    for name in source_names:
        source_leaf = re.split(r"[\\/]", str(name or "data"))[-1]
        stem = safe(source_leaf.rsplit(".", 1)[0])
        if stem and stem not in stems:
            stems.append(stem)
    source_stem = "_vs_".join(stems)
    parts = [part for part in (source_stem, safe(suffix)) if part]
    return f'{"_".join(parts) or "data"}.{extension.lower()}'


def image_scale(image_format: str) -> int:
    """旧平台规则：PNG 放大 3 倍，SVG 保持 1 倍。"""
    return 3 if image_format.lower() == "png" else 1
