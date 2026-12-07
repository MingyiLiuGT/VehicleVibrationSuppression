"""Publication Figure 1: MPC learning and the actual suspension signal paths.

Vector primitives are written to both SVG and PDF; the embedded PNG is rendered
from the PDF. This figure is schematic and contains no simulated result curves.
"""
from pathlib import Path
import argparse
import html
import importlib.util
import math
import shutil
import subprocess

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import toColor

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = Path(__file__).resolve().parent / "results/final/figures"
INK, BLUE, PALE, GRAY = "#30373d", "#496d85", "#e2ebf1", "#aab4bc"
AUX, WARM = "#758189", "#e7dfd1"


class Drawing:
    W, H = 1000, 662

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        fonts = ROOT / "revision3/.deps/matplotlib/mpl-data/fonts/ttf"
        if not fonts.exists():
            spec = importlib.util.find_spec("matplotlib")
            if spec is None:
                raise RuntimeError("Install matplotlib to provide the publication fonts")
            fonts = Path(spec.origin).parent / "mpl-data/fonts/ttf"
        for tag, filename in [("regular", "DejaVuSans.ttf"),
                              ("bold", "DejaVuSans-Bold.ttf"),
                              ("italic", "DejaVuSans-Oblique.ttf")]:
            pdfmetrics.registerFont(TTFont(tag, str(fonts / filename)))
        self.pdf = canvas.Canvas(str(self.folder / "figure1.pdf"),
                                 pagesize=(511.2, 338.4144), invariant=True)
        self.pdf.setTitle("Preview suspension control: learning and signal flow")
        self.pdf.setAuthor("")
        self.pdf.scale(.5112, .5112)
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="511.2pt" height="338.4144pt" viewBox="0 0 {self.W} {self.H}">',
                    '<rect width="1000" height="662" fill="white"/>']
        self.labels = []

    def line(self, points, color=INK, width=1.5, dash=False):
        d = " ".join(("M" if i == 0 else "L") + f"{x:.3f},{y:.3f}" for i, (x, y) in enumerate(points))
        ds = ' stroke-dasharray="6 4"' if dash else ""
        self.svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{ds}/>')
        c = self.pdf
        c.setStrokeColor(toColor(color)); c.setLineWidth(width)
        c.setLineCap(1); c.setLineJoin(1); c.setDash([6, 4] if dash else [])
        p = c.beginPath(); p.moveTo(points[0][0], self.H - points[0][1])
        for x, y in points[1:]: p.lineTo(x, self.H - y)
        c.drawPath(p); c.setDash([])

    def arrow(self, points, color=INK, width=1.5, dash=False, head=7):
        self.line(points, color, width, dash)
        (x0, y0), (x, y) = points[-2:]
        a = math.atan2(y - y0, x - x0)
        sides = [(x - head * math.cos(a - .40), y - head * math.sin(a - .40)),
                 (x, y), (x - head * math.cos(a + .40), y - head * math.sin(a + .40))]
        self.line(sides, color, width)

    def box(self, x, y, w, h, fill="white", color=INK, width=1.5):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{color}" stroke-width="{width}"/>')
        c = self.pdf; c.setFillColor(toColor(fill)); c.setStrokeColor(toColor(color)); c.setLineWidth(width)
        c.rect(x, self.H - y - h, w, h, stroke=1, fill=1)

    def circle(self, x, y, radius, fill="white", color=INK, width=1.4):
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{fill}" stroke="{color}" stroke-width="{width}"/>')
        c = self.pdf; c.setFillColor(toColor(fill)); c.setStrokeColor(toColor(color)); c.setLineWidth(width)
        c.circle(x, self.H - y, radius, stroke=1, fill=1)

    def text(self, x, y, label, size=17, anchor="middle", color=INK, font="regular"):
        # y is the text baseline in the SVG's top-down coordinates.
        w = pdfmetrics.stringWidth(label, font, size)
        left = x - (w / 2 if anchor == "middle" else w if anchor == "end" else 0)
        assert left >= 0 and left + w <= self.W and 0 < y < self.H, (label, left, w, y)
        weight = ' font-weight="bold"' if font == "bold" else ""
        italic = ' font-style="oblique"' if font == "italic" else ""
        self.svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans,Arial,sans-serif" font-size="{size}" fill="{color}"{weight}{italic}>{html.escape(label)}</text>')
        c = self.pdf; c.setFillColor(toColor(color)); c.setFont(font, size)
        c.drawString(left, self.H - y, label)
        self.labels.append((label, x, y))

    def spring(self, x, top, bottom, spread=7, turns=5):
        lead = (bottom - top) * .16
        pts = [(x, top), (x, top + lead)]
        for j in range(2 * turns):
            pts.append((x + (-1 if j % 2 == 0 else 1) * spread,
                        top + lead + (j + .5) * (bottom - top - 2 * lead) / (2 * turns)))
        pts.extend([(x, bottom - lead), (x, bottom)])
        self.line(pts)

    def damper(self, x, top, bottom):
        mid = (top + bottom) / 2
        self.line([(x, top), (x, mid + 2)])
        self.line([(x - 9, mid + 2), (x + 9, mid + 2)])
        self.line([(x - 12, mid - 10), (x - 12, mid + 17), (x + 12, mid + 17), (x + 12, mid - 10)])
        self.line([(x, mid + 17), (x, bottom)])

    def network(self, columns, radii=4.4, line_width=.60):
        for left, right in zip(columns, columns[1:]):
            for x, y in left:
                for xx, yy in right:
                    self.line([(x, y), (xx, yy)], color="#c2ccd3", width=line_width)
        for column in columns:
            for x, y in column:
                self.circle(x, y, radii, PALE, BLUE, 1.1)

    def save(self):
        self.pdf.showPage(); self.pdf.save()
        self.svg.append("</svg>")
        (self.folder / "figure1.svg").write_text("\n".join(self.svg), encoding="utf-8")
        binary = shutil.which("pdftoppm")
        if not binary: raise RuntimeError("pdftoppm is required to rasterize the vector figure")
        subprocess.run([binary, "-png", "-singlefile", "-r", "600",
                        str(self.folder / "figure1.pdf"), str(self.folder / "figure1")], check=True)


def draw_framework(out=DEFAULT):
    d = Drawing(out)
    # Separate the training workflow from the control signal diagram. Only the
    # deployed policy contains a network drawing, avoiding duplicate networks.
    d.text(20, 28, "(a) Offline policy learning", 21, anchor="start")
    d.text(113, 66, "Roads and states", 18)
    for j, col in enumerate([GRAY, BLUE]):
        d.line([(40 + 1.2 * i, 99 + 24 * j + 6 * math.sin(i / 10)
                 + 3 * math.sin(i / 4)) for i in range(121)], color=col, width=1.6)
    d.text(113, 163, "m₁ … m₈", 18, font="italic")
    d.arrow([(204, 111), (275, 111)])
    d.box(277, 74, 200, 78, color=BLUE)
    d.text(377, 106, "Preview MPC", 20)
    d.text(377, 134, "|u| ≤ uₘₐₓ", 17, font="italic")
    d.arrow([(479, 111), (613, 111)])
    d.text(547, 97, "Paired labels", 16)
    d.box(615, 74, 290, 78, fill="#f5f8fa", color=BLUE)
    d.text(760, 106, "Policy learning", 20)
    d.text(760, 133, "Action + mass-difference loss", 16)
    d.arrow([(907, 111), (949, 111)], color=BLUE)
    d.text(972, 117, "θ", 22, font="italic", color=BLUE)
    d.line([(20, 195), (980, 195)], color="#c8ced2", width=1.0)

    d.text(20, 233, "(b) Preview suspension control", 21, anchor="start")

    # Three input levels (road, vibration state and mass) enter one policy.
    # Auxiliary model/refinement details remain in the manuscript equations.
    d.text(167, 283, "Road preview", 19)
    d.line([(75 + 1.5 * i, 321 - 21 * math.exp(-((i - 70) / 15) ** 2)
             + 1.5 * math.sin(i / 9)) for i in range(121)], color=BLUE, width=2)
    d.line([(98, 304), (98, 332)], color=GRAY, width=1.0, dash=True)
    d.arrow([(268, 318), (330, 318), (330, 349), (398, 349)], color=BLUE)
    d.text(354, 337, "R", 18, font="bold", color=BLUE)
    d.arrow([(98, 333), (98, 384)], color=AUX, width=1.3)
    d.text(110, 361, "r", 16, anchor="start", font="italic", color=AUX)

    d.box(75, 386, 205, 73, color=AUX)
    d.text(177, 414, "Vibration state", 19)
    d.text(177, 440, "Prediction / reference shift", 14.5)
    d.arrow([(282, 422), (398, 422)])
    d.text(339, 410, "x", 19, font="italic")

    d.box(400, 313, 235, 194, fill="#f3f7f9", color=BLUE, width=1.8)
    d.text(517, 344, "Neural controller", 20, color=BLUE)
    d.network([[(426, y) for y in [384, 417, 450]],
               [(480, y) for y in [372, 402, 432, 462]],
               [(536, y) for y in [372, 402, 432, 462]],
               [(608, 417)]], radii=5, line_width=.7)
    tail = "(x, R, m̂)"
    start = 517 - (20 + pdfmetrics.stringWidth(tail, "italic", 18)) / 2
    d.text(start, 490, "π", 19, anchor="start", font="italic", color=BLUE)
    d.text(start + 12, 494, "θ", 12, anchor="start", font="italic", color=BLUE)
    d.text(start + 20, 490, tail, 18, anchor="start", font="italic", color=BLUE)

    d.arrow([(637, 417), (684, 417)], width=1.7)
    d.text(652, 403, "u", 19, font="italic")
    d.text(659, 407, "raw", 10.5, anchor="start", font="italic")
    d.text(720, 372, "Force limit", 18)
    d.box(686, 387, 68, 60)
    d.line([(694, 418), (746, 418)], color=GRAY, width=.8)
    d.line([(720, 393), (720, 442)], color=GRAY, width=.8)
    d.line([(694, 434), (707, 434), (734, 401), (746, 401)], color=BLUE, width=2)
    d.text(720, 474, "±500 N", 17)
    d.arrow([(756, 417), (802, 417)], width=1.7)
    d.text(779, 404, "u", 19, font="italic")

    # The mechanical model is the visual endpoint of the main horizontal path.
    d.text(882, 283, "Suspension", 19)
    d.box(807, 304, 150, 41, fill="#c1d5e2", color=BLUE)
    d.text(882, 333, "mₛ", 24, font="italic")
    d.line([(816, 345), (816, 403)])
    d.circle(816, 417, 13, fill="white", color=BLUE, width=1.6)
    d.text(816, 422, "u", 17, font="italic", color=BLUE)
    d.line([(816, 431), (816, 496)])
    d.spring(863, 345, 496, spread=8, turns=5)
    d.damper(922, 345, 496)
    d.text(848, 429, "kₛ", 18, anchor="end", font="italic")
    d.text(940, 429, "cₛ", 18, anchor="start", font="italic")
    d.box(807, 496, 150, 31, fill="#e9eef1")
    d.text(882, 519, "mᵤ", 23, font="italic")
    d.spring(882, 527, 594, spread=8, turns=4)
    d.text(903, 567, "kₜ", 18, anchor="start", font="italic")
    d.line([(785 + i * 1.55, 596 + 3 * math.sin((i - 62) / 18))
            for i in range(121)], width=1.8)
    d.text(952, 620, "r", 18, font="italic")

    # Calibration and dynamic tracking share a compact auxiliary region.
    # This is a functional diagram: the measured equilibrium is not computed
    # from the static mass estimate. Prediction and reference transport remain
    # distinct operating modes inside state preparation.
    d.box(75, 539, 560, 66, color=GRAY, width=1.2)
    d.line([(344, 551), (344, 593)], color=GRAY, width=.9)
    d.box(94, 549, 34, 14, fill=WARM, color="#8b8374", width=1.0)
    d.spring(111, 563, 593, spread=5, turns=3)
    d.line([(94, 594), (129, 594)], width=1)
    for i in range(5): d.line([(96 + i * 7, 594), (92 + i * 7, 599)], color=GRAY, width=.8)
    d.text(235, 565, "Static calibration", 18)
    d.text(235, 589, "after loading", 15, color=AUX)
    d.line([(367 + i * .48, 581 - 20 * (1 - math.exp(-i / 17))) for i in range(101)], color=BLUE, width=1.4)
    d.line([(367, 559), (415, 559)], color=GRAY, width=1, dash=True)
    d.text(524, 565, "RLS tracking", 18)
    d.text(524, 589, "during load transfer", 15, color=AUX)
    d.arrow([(177, 537), (177, 461)], color=AUX, width=1.3)
    d.text(188, 491, "m̂ and", 15, anchor="start", color=AUX)
    d.text(188, 511, "reference", 15, anchor="start", color=AUX)
    d.arrow([(517, 537), (517, 509)], color=AUX, width=1.3)
    d.text(532, 529, "m̂", 18, anchor="start", color=AUX)

    # One external feedback bus avoids crossing the forward control path.
    d.arrow([(957, 325), (983, 325), (983, 638), (40, 638), (40, 422), (73, 422)], width=1.4)
    d.arrow([(40, 572), (73, 572)], color=AUX, width=1.3)
    d.circle(40, 572, 2, INK, INK, .5)
    d.text(507, 630, "Feedback measurements", 16)
    d.save()
    print("Wrote vector PDF/SVG and 600-dpi PNG:", d.folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=DEFAULT)
    draw_framework(p.parse_args().output)
