"""Logo tiles for the benchmark chart.

Official vendor logos are trademarks and are not redistributed with this
package. Two options, in order of preference:

1. **Drop in the real ones.** Put ``<key>.svg`` in ``seedance/bench/logos/``
   (e.g. ``sora.svg``, ``veo.svg``) and it is embedded automatically, scaled
   into the tile. That is what the chart is designed for.
2. **Use the built-in monograms.** Without a file, a clean geometric letter
   tile is drawn instead — same size, same rounded-square language, no
   trademark issues.

Keys are stable identifiers (``seedance``, ``wan``, ``sora``, ...) so a results
file written today keeps working when you add real logo assets tomorrow.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, Optional

__all__ = ["LogoStyle", "LOGOS", "logo_tile_svg", "logo_dir", "available_logo_files"]


@dataclass(frozen=True)
class LogoStyle:
    """A monogram tile: short label, tile fill, glyph colour."""

    label: str
    fill: str = "#1A1C21"
    fg: str = "#FFFFFF"
    radius: int = 10


# Muted tiles by default so the bars carry the colour, exactly like the
# reference chart: the logo row reads as a quiet index, not a second palette.
_PLATE = "#1A1C21"

LOGOS: Dict[str, LogoStyle] = {
    # our own entries invert, so the subject of the chart reads first
    "seedance": LogoStyle("SD", fill="#F2F2F4", fg="#101114"),
    "seedance-suite": LogoStyle("S", fill="#F2F2F4", fg="#101114"),
    # everyone else: dark plate, white mark
    "wan": LogoStyle("W", fill=_PLATE),
    "alibaba": LogoStyle("A", fill=_PLATE),
    "bytedance": LogoStyle("B", fill=_PLATE),
    "sora": LogoStyle("O", fill=_PLATE),
    "openai": LogoStyle("O", fill=_PLATE),
    "veo": LogoStyle("V", fill=_PLATE),
    "google": LogoStyle("G", fill=_PLATE),
    "kling": LogoStyle("K", fill=_PLATE),
    "kuaishou": LogoStyle("KS", fill=_PLATE),
    "runway": LogoStyle("R", fill=_PLATE),
    "pika": LogoStyle("P", fill=_PLATE),
    "luma": LogoStyle("L", fill=_PLATE),
    "hunyuan": LogoStyle("H", fill=_PLATE),
    "tencent": LogoStyle("T", fill=_PLATE),
    "cogvideo": LogoStyle("C", fill=_PLATE),
    "zhipu": LogoStyle("Z", fill=_PLATE),
    "ltx": LogoStyle("LT", fill=_PLATE),
    "mochi": LogoStyle("M", fill=_PLATE),
    "svd": LogoStyle("SV", fill=_PLATE),
    "opensora": LogoStyle("OS", fill=_PLATE),
    "videopoet": LogoStyle("VP", fill=_PLATE),
    "minimax": LogoStyle("MM", fill=_PLATE),
    "hailuo": LogoStyle("HL", fill=_PLATE),
    "vidu": LogoStyle("VD", fill=_PLATE),
    "meta": LogoStyle("M", fill=_PLATE),
    "huggingface": LogoStyle("HF", fill=_PLATE),
    "nvidia": LogoStyle("NV", fill=_PLATE),
    "generic": LogoStyle("?", fill="#17181C", fg="#8A8F98"),
}


def logo_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "logos")


def available_logo_files() -> Dict[str, str]:
    """Map of ``key -> path`` for user-supplied SVG logos."""
    directory = logo_dir()
    if not os.path.isdir(directory):
        return {}
    out = {}
    for entry in sorted(os.listdir(directory)):
        if entry.lower().endswith(".svg"):
            out[entry[:-4].lower()] = os.path.join(directory, entry)
    return out


_SVG_OPEN = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
_SVG_CLOSE = re.compile(r"</svg>\s*$", re.IGNORECASE)
_XML_DECL = re.compile(r"<\?xml[^>]*\?>", re.IGNORECASE)
_DOCTYPE = re.compile(r"<!DOCTYPE[^>]*>", re.IGNORECASE)
_VIEWBOX = re.compile(r'viewBox\s*=\s*"([^"]+)"', re.IGNORECASE)
_WIDTH = re.compile(r'\bwidth\s*=\s*"([\d.]+)', re.IGNORECASE)
_HEIGHT = re.compile(r'\bheight\s*=\s*"([\d.]+)', re.IGNORECASE)


_HAS_COLOR = re.compile(r'fill\s*=\s*"(?!none|currentColor)[^"]+"', re.IGNORECASE)


def _embed_file(
    path: str,
    x: float,
    y: float,
    size: float,
    radius: int,
    tile: str = "#1A1C21",
    glyph: str = "#FFFFFF",
) -> Optional[str]:
    """Inline a brand SVG, scaled and recoloured to fit the tile.

    Both icon collections ship monochrome marks: lobe-icons puts
    ``fill="currentColor"`` on the root element (which is discarded when the
    inner content is inlined), and Simple Icons sets no fill at all, which
    defaults to black and vanishes on a dark tile. So unless the file carries
    real colours of its own, the glyph is forced to ``glyph``.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = handle.read()
    except OSError:
        return None

    head = _SVG_OPEN.search(raw)
    if not head:
        return None
    viewbox = _VIEWBOX.search(head.group(0))
    if viewbox:
        parts = [float(v) for v in viewbox.group(1).replace(",", " ").split()]
        vw, vh = (parts[2], parts[3]) if len(parts) == 4 else (size, size)
    else:
        w = _WIDTH.search(head.group(0))
        h = _HEIGHT.search(head.group(0))
        vw = float(w.group(1)) if w else size
        vh = float(h.group(1)) if h else size
    vw, vh = max(vw, 1e-6), max(vh, 1e-6)

    inner = raw[head.end():]
    inner = _SVG_CLOSE.sub("", inner)
    inner = _XML_DECL.sub("", inner)
    inner = _DOCTYPE.sub("", inner)

    inner = inner.replace('fill="currentColor"', f'fill="{glyph}"')
    wrap_open, wrap_close = "", ""
    if not _HAS_COLOR.search(inner):
        wrap_open, wrap_close = f'<g fill="{glyph}">', "</g>"

    pad = size * 0.2
    scale = min((size - 2 * pad) / vw, (size - 2 * pad) / vh)
    dx = x + (size - vw * scale) / 2
    dy = y + (size - vh * scale) / 2
    return (
        f'<g><rect x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" '
        f'rx="{radius}" fill="{tile}"/>'
        f'<g transform="translate({dx:.2f},{dy:.2f}) scale({scale:.4f})">'
        f'{wrap_open}{inner}{wrap_close}</g></g>'
    )


def logo_tile_svg(key: str, x: float, y: float, size: float = 44.0) -> str:
    """Return an SVG fragment for one logo tile at ``(x, y)``."""
    key = (key or "generic").lower()
    style = LOGOS.get(key, LOGOS["generic"])
    files = available_logo_files()
    if key in files:
        embedded = _embed_file(
            files[key], x, y, size, style.radius, tile=style.fill, glyph=style.fg
        )
        if embedded:
            return embedded

    font_size = size * (0.44 if len(style.label) <= 1 else 0.34)
    return (
        f'<g><rect x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" '
        f'rx="{style.radius}" fill="{style.fill}"/>'
        f'<text x="{x + size / 2:.1f}" y="{y + size / 2:.1f}" fill="{style.fg}" '
        f'font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="{font_size:.1f}" '
        f'font-weight="700" text-anchor="middle" dominant-baseline="central" '
        f'letter-spacing="0.5">{style.label}</text></g>'
    )
