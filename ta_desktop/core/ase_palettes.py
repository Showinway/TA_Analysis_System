"""Read Adobe ASE swatches and keep user palettes between app launches."""

import json
import math
import struct
from pathlib import Path


LIBRARY = Path(__file__).with_name("color_palettes.json")


def _hex(values):
    return "#" + "".join(f"{round(max(0, min(1, value)) * 255):02X}" for value in values)


def _lab_rgb(lab):
    l, a, b = lab
    fy = (l + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    def inverse(value):
        return value ** 3 if value ** 3 > 0.008856 else (value - 16 / 116) / 7.787
    x, y, z = inverse(fx) * 0.95047, inverse(fy), inverse(fz) * 1.08883
    linear = (3.2406*x - 1.5372*y - .4986*z,
              -.9689*x + 1.8758*y + .0415*z,
              .0557*x - .2040*y + 1.0570*z)
    return tuple(12.92*v if v <= .0031308 else 1.055*v**(1/2.4)-.055 for v in linear)


def parse_ase(content):
    if len(content) < 12 or content[:4] != b"ASEF":
        raise ValueError("不是有效的 ASE 色板文件")
    count = struct.unpack_from(">I", content, 8)[0]
    offset, colors = 12, []
    for _ in range(count):
        if offset + 6 > len(content):
            raise ValueError("ASE 文件不完整")
        kind, length = struct.unpack_from(">HI", content, offset)
        offset += 6
        block = content[offset:offset + length]
        if len(block) != length:
            raise ValueError("ASE 色块不完整")
        offset += length
        if kind != 1:
            continue
        if len(block) < 8:
            raise ValueError("ASE 色块格式无效")
        name_length = struct.unpack_from(">H", block)[0]
        name_end = 2 + name_length * 2
        if name_end + 4 > len(block):
            raise ValueError("ASE 颜色名称不完整")
        name = block[2:name_end].decode("utf-16-be").rstrip("\x00") or f"颜色 {len(colors)+1}"
        model = block[name_end:name_end+4]
        components = {b"RGB ": 3, b"CMYK": 4, b"Gray": 1, b"LAB ": 3}.get(model)
        if components is None or name_end + 4 + components * 4 > len(block):
            continue
        values = struct.unpack_from(">" + "f" * components, block, name_end + 4)
        if not all(math.isfinite(value) for value in values):
            continue
        if model == b"RGB ":
            rgb = values
        elif model == b"CMYK":
            c, m, y, k = values
            rgb = ((1-c)*(1-k), (1-m)*(1-k), (1-y)*(1-k))
        elif model == b"Gray":
            rgb = values * 3
        else:
            rgb = _lab_rgb(values)
        colors.append({"name": name, "hex": _hex(rgb)})
    if not colors:
        raise ValueError("ASE 文件中没有可用颜色")
    return colors


def load_library(path=LIBRARY):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_palette(name, colors, path=LIBRARY):
    library = load_library(path)
    library[name] = colors
    path.write_text(json.dumps(library, ensure_ascii=False, indent=2), encoding="utf-8")
    return library
