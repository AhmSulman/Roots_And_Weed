"""Generate the app icon, presplash and Play Store graphics.

Run from the repo root:  py -3.12 assets/make_graphics.py
Colors follow the app theme (KivyMD dark, Teal primary, Amber accent).
"""
import math
import os

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
BG_TOP = (22, 30, 36)
BG_BOTTOM = (12, 16, 19)
TEAL = (0, 150, 136)
TEAL_LIGHT = (77, 208, 194)
AMBER = (255, 193, 7)
WHITE = (236, 240, 241)
FONT_BOLD = r"C:\Windows\Fonts\bahnschrift.ttf"


def gradient(w, h, top=BG_TOP, bottom=BG_BOTTOM):
    img = Image.new("RGB", (w, h))
    px = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(h - 1, 1)
        px.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    return img


def draw_mark(img, cx, cy, r, scale=4):
    """Circle of 12 pitch-class dots (one lit in amber) around waveform bars."""
    w, h = img.size
    big = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    cx, cy, r = cx * scale, cy * scale, r * scale
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=TEAL + (255,), width=int(r * 0.06))
    for i in range(12):
        a = -math.pi / 2 + i * math.pi / 6
        x, y = cx + r * 0.80 * math.cos(a), cy + r * 0.80 * math.sin(a)
        lit = i == 9  # A, counting C at the top
        dr = r * (0.085 if lit else 0.055)
        d.ellipse([x - dr, y - dr, x + dr, y + dr], fill=(AMBER if lit else TEAL_LIGHT) + (255,))
    heights = [0.22, 0.42, 0.62, 0.36, 0.52, 0.28, 0.16]
    bw = r * 0.085
    gap = r * 0.06
    total = len(heights) * bw + (len(heights) - 1) * gap
    x0 = cx - total / 2
    for i, hh in enumerate(heights):
        x = x0 + i * (bw + gap)
        half = r * hh / 2 * 1.25
        d.rounded_rectangle([x, cy - half, x + bw, cy + half], radius=bw / 2, fill=WHITE + (255,))
    big = big.resize((w, h), Image.LANCZOS)
    img.paste(big, (0, 0), big)


def rounded_mask(size, radius):
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    return m


def icon(size=512):
    # Full-bleed square: Play Store and Android apply their own mask.
    img = gradient(size, size)
    draw_mark(img, size / 2, size / 2, size * 0.36)
    return img


def presplash(w=1080, h=1920):
    img = gradient(w, h)
    draw_mark(img, w / 2, h * 0.42, w * 0.26)
    d = ImageDraw.Draw(img)
    f1 = ImageFont.truetype(FONT_BOLD, 96)
    f2 = ImageFont.truetype(FONT_BOLD, 44)
    d.text((w / 2, h * 0.62), "OKF", font=f1, fill=WHITE, anchor="mm")
    d.text((w / 2, h * 0.67), "Octave Key Finder", font=f2, fill=TEAL_LIGHT, anchor="mm")
    return img


def feature_graphic(w=1024, h=500):
    img = gradient(w, h, (24, 34, 40), (10, 14, 17))
    draw_mark(img, 250, h / 2, 165)
    d = ImageDraw.Draw(img)
    d.text((470, 175), "OKF", font=ImageFont.truetype(FONT_BOLD, 110), fill=WHITE, anchor="lm")
    d.text((474, 262), "Octave Key Finder", font=ImageFont.truetype(FONT_BOLD, 44), fill=TEAL_LIGHT, anchor="lm")
    d.text((474, 330), "Key · BPM · Stems · Live mic", font=ImageFont.truetype(FONT_BOLD, 32), fill=AMBER, anchor="lm")
    return img


if __name__ == "__main__":
    icon(512).save(os.path.join(HERE, "icon.png"))
    presplash().save(os.path.join(HERE, "presplash.png"))
    store = os.path.join(HERE, "store")
    os.makedirs(store, exist_ok=True)
    icon(512).save(os.path.join(store, "play_icon_512.png"))
    feature_graphic().save(os.path.join(store, "feature_graphic_1024x500.png"))
    print("written to", HERE)
