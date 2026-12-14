"""Make docs/social-preview.png (1280x640, GitHub's social preview size).

A frame of docs/demo.gif next to the title and tagline. Needs Pillow and
matplotlib (for its bundled DejaVu fonts): the "analysis" dependency group.

    uv run --group analysis python scripts/make_social_preview.py
"""

from __future__ import annotations

from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FRAME = 82  # round 38: Haiku accepts a deal, with its message on screen
W, H = 1280, 640
BG = (252, 252, 251)
TEXT = (11, 11, 11)
TEXT_2 = (82, 81, 78)
MUTED = (122, 121, 116)
ACCENT = (42, 120, 214)
LINE = (207, 205, 198)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def main() -> None:
    gif = Image.open(ROOT / "docs" / "demo.gif")
    gif.seek(FRAME)
    frame = gif.convert("RGB")
    fw = 720
    frame = frame.resize((fw, round(frame.height * fw / frame.width)), Image.LANCZOS)

    img = Image.new("RGB", (W, H), BG)
    fx, fy = W - fw - 40, (H - frame.height) // 2
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((fx - 2, fy - 2, fx + fw + 1, fy + frame.height + 1), radius=8, outline=LINE, width=2)
    img.paste(frame, (fx, fy))

    x = 56
    d.text((x, 150), "Handel", font=font(92, bold=True), fill=TEXT)
    y = 270
    for line in ("LLM agents, bots and a", "self-play RL agent haggle", "over a property-trading", "board game."):
        d.text((x, y), line, font=font(29), fill=TEXT_2)
        y += 40
    d.text((x, y + 18), "Who negotiates best?", font=font(32, bold=True), fill=ACCENT)
    d.text((x, H - 70), "zorzalabs.github.io/handel", font=font(22), fill=MUTED)

    out = ROOT / "docs" / "social-preview.png"
    img.save(out, optimize=True)
    print(f"{out.relative_to(ROOT)} {img.size[0]}x{img.size[1]}, {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
