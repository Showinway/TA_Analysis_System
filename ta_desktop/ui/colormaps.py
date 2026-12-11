"""Shared display palettes for all two-dimensional plots."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtGui import QColor
from ..core.ase_palettes import load_library

DEFAULT_HEATMAP_PALETTE = "蓝红十二色"
DEFAULT_HEATMAP_COLORS = (
    "#004773", "#0268AF", "#03A2FE", "#52B9FC", "#7FD0F9", "#B7E7FE",
    "#FBC2C0", "#FA918E", "#F47570", "#FB3E38", "#CE0300", "#810502",
)


def color_map(name=DEFAULT_HEATMAP_PALETTE):
    colors = (DEFAULT_HEATMAP_COLORS if name == DEFAULT_HEATMAP_PALETTE else
              [item["hex"] for item in load_library().get(name, [])])
    if colors:
        return pg.ColorMap(np.linspace(0, 1, len(colors)),
                           [QColor(color).getRgb()[:3] for color in colors])
    try:
        return pg.colormap.get(name)
    except ValueError:
        return pg.colormap.get("viridis")
