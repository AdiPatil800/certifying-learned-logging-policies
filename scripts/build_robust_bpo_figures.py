"""Rebuild the camera-ready Figure 1 from saved DOpt and CartPole records.

Requires Python 3.10+, ReportLab, and the URW Helvetica fonts in TeX Live.
Pass --results /path/to/results and --output figure.pdf to override the defaults.
No experiments are run. Coordinates and line widths are in PDF points.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as stat
import subprocess
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as metrics
from reportlab.pdfgen.canvas import Canvas


HERE = Path(__file__).resolve().parent
REPO = HERE.parent if (HERE.parent / "results").is_dir() else HERE.parents[1] / "github_release"
WIDTH, HEIGHT = 494, 200
TOP, BOTTOM = 40, HEIGHT - 33
INK, GRAY, GRID = "#162639", "#485667", "#CCD5DD"
BLUE, RUST, WHITE = "#005993", "#AE4018", "#FFFFFF"


def check_value(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError(f"Saved summary {actual} differs from recomputed value {expected}")


def read_series(folder):
    """Check each plotted summary against individual fits, including exact fallback."""
    dopt = json.loads((folder / "robust_bpo_dopt_audit.json").read_text())
    cart = json.loads((folder / "robust_bpo_stochastic_cartpole_blocks.json").read_text())
    left, right = [], []
    for n in (2, 5, 20, 100):
        def cell(row):
            return row["audit_sample_size"] == 10000 and row["training_transitions_per_cell"] == n
        rows = [r for r in dopt["records"] if cell(r)]
        if len(rows) != 100 or len({r["replicate"] for r in rows}) != 100:
            raise ValueError("Expected 100 DOpt fits per training size")
        summary, = [r for r in dopt["summary"] if cell(r)]
        estimates = []
        for key in ("plugin", "selected"):
            sample = [r[key + "_variance_ratio"] for r in rows]
            mean = stat.mean(sample)
            radius = 1.9842169515 * stat.stdev(sample) / math.sqrt(len(rows))
            check_value(summary[key + "_mean_variance_ratio"], mean)
            lo, hi = summary[key + "_mean_ratio_95_t_interval"]
            check_value(lo, mean - radius)
            check_value(hi, mean + radius)
            estimates.append((lo, mean, hi))
        tail = summary["plugin_ratio_95th_percentile"]
        check_value(tail, stat.quantiles([r["plugin_variance_ratio"] for r in rows],
                                        n=100, method="inclusive")[94])
        harmful = sum(r["plugin_worse_than_on_policy"] for r in rows)
        if any(r["selected_variance_ratio"] > 1 + 1e-10 for r in rows):
            raise ValueError("The DOpt caption needs to be revised")
        left.append((n, estimates, tail, harmful))
    for k in (3, 5, 10):
        def cell(row):
            return row["audit_sample_size"] == 50000 and row["block_length"] == k
        rows = [r for r in cart["records"] if cell(r)]
        if len(rows) != 20 or len({r["proposal_seed"] for r in rows}) != 20:
            raise ValueError("Expected 20 independent fits per block length")
        summary, = [r for r in cart["summary"] if cell(r)]
        value = stat.mean(r["scalar_selected_variance_ratio"] for r in rows)
        gradient = stat.mean(r["gradient_selected_trace_ratio"] for r in rows)
        check_value(value, summary["scalar_unconditional_ratio"]["mean"])
        check_value(gradient, summary["gradient_unconditional_ratio"]["mean"])
        strict = sum(r["gradient_strictly_certified"] for r in rows)
        check_value(strict, summary["gradient_strict_count"])
        if k == 10 and any(r["gradient_selected_index"] != 0 for r in rows):
            raise ValueError("The fallback annotation needs to be revised")
        right.append((k, value, gradient, strict))
    return left, right


def register_fonts():
    def find(filename):
        return subprocess.check_output(["kpsewhich", filename], text=True).strip()
    for alias, base in (("Sans", "uhvr8a"), ("Bold", "uhvb8a"), ("Italic", "uhvro8a")):
        face = metrics.EmbeddedType1Face(find(base + ".afm"), find(base + ".pfb"))
        metrics.registerTypeFace(face)
        metrics.registerFont(metrics.Font(alias, face.name, "WinAnsiEncoding"))


def draw(destination, left, right):
    register_fonts()
    c = Canvas(str(destination), pagesize=(WIDTH, HEIGHT), invariant=True,
               initialFontName="Sans", initialFontSize=10, pageCompression=1)
    c.setTitle("Learned DOpt and stochastic CartPole | Figure 1")
    c.setAuthor("Aditya Satish Patil")
    c.setLineJoin(1)

    def label(x, y, text, size=9.5, font="Sans", color=INK, align="center", rotate=0):
        c.saveState()
        c.translate(x, HEIGHT - y)
        c.rotate(rotate)
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        width = metrics.stringWidth(text, font, size)
        dx = {"center": -width/2, "left": 0, "right": -width}[align]
        c.drawString(dx, -size * 0.34, text)
        c.restoreState()

    def line(points, color, width=0.65, dash=()):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.setDash(list(dash))
        path = c.beginPath()
        path.moveTo(points[0][0], HEIGHT - points[0][1])
        for x, y in points[1:]:
            path.lineTo(x, HEIGHT - y)
        c.drawPath(path)

    def mark(x, y, shape, color, r=2.3, hollow=False):
        y = HEIGHT - y
        c.setDash([])
        c.setLineWidth(1.25 if hollow else 0.7)
        c.setFillColor(HexColor(WHITE if hollow else color))
        c.setStrokeColor(HexColor(color if hollow else WHITE))
        if shape == "circle":
            c.circle(x, y, r, stroke=1, fill=1)
        elif shape == "square":
            c.rect(x-r, y-r, 2*r, 2*r, stroke=1, fill=1)
        else:
            path = c.beginPath()
            path.moveTo(x, y + 1.25*r)
            path.lineTo(x - 1.18*r, y - r)
            path.lineTo(x + 1.18*r, y - r)
            path.close()
            c.drawPath(path, fill=1, stroke=1)

    def heading(start, letter, title, sample):
        label(start, 7, letter + "  " + title, 11.1, "Bold", align="left")
        label(start + 234, 7, sample, 9.5, color=GRAY, align="right")
        line([(start,16), (start+234,16)], INK, 0.75)

    def key(x, text, shape, color, hollow=False):
        mark(x, 27, shape, color, 2.7, hollow)
        label(x+6, 27, text, 9.4, align="left")

    def axes(x0, x1, scale, ticks, xlabels, ylabel, xlabel, decimals):
        label(x0 - 33, (TOP+BOTTOM)/2, ylabel, 9.8, rotate=90)
        for tick in ticks:
            y = scale(tick)
            base = tick == 1
            line([(x0,y),(x1,y)], GRAY if base else GRID,
                 0.95 if base else 0.55, (3.2,2.4) if base else ())
            label(x0-5, y, f"{tick:.{decimals}f}", 9.3,
                  "Bold" if base else "Sans", INK if base else GRAY, "right")
        line([(x0,TOP),(x0,BOTTOM),(x1,BOTTOM)], GRAY, 0.7)
        for pos, text in xlabels:
            line([(pos,BOTTOM),(pos,BOTTOM+3)], GRAY, 0.75)
            label(pos, BOTTOM+10, str(text), 9.5, color=GRAY)
        x_mid = (x0+x1)/2
        if xlabel == "Block length":
            label(x_mid-5, HEIGHT-7, xlabel, 10)
            label(x_mid+29, HEIGHT-7, "K", 10, "Italic")
        else:
            label(x_mid, HEIGHT-7, xlabel, 10)

    heading(2, "(a)", "Learned DOpt", "10,000 audits")
    key(7, "Plug-in mean", "square", RUST)
    key(80, "Selected mean", "circle", BLUE)
    key(162, "95th percentile", "triangle", INK, True)
    heading(258, "(b)", "Stochastic CartPole", "50,000 audits")
    key(263, "Value", "circle", BLUE)
    key(329, "Gradient", "square", RUST)
    key(407, "Fallback", "square", RUST, True)

    # The paired means are dodged equally around their true log-axis locations.
    xa = lambda n: 53 + 168 * math.log(n/2) / math.log(50)
    ya = lambda v: BOTTOM - (v - .5) * (BOTTOM - TOP) / .95
    axes(40, 235, ya, [.6,.8,1,1.2,1.4], [(xa(n),n) for n,*_ in left],
         "Variance ratio", "Offline transitions per cell (log scale)", 1)
    line([(xa(n),ya(tail)) for n,_,tail,_ in left], INK, 1.1, (3.5,2.3))
    for n, estimates, tail, _ in left:
        mark(xa(n),ya(tail),"triangle",INK,2.6,True)
        for (lo,mean,hi), dx, color, symbol in zip(estimates, (-6,6),
                                                    (RUST,BLUE), ("square","circle")):
            x = xa(n) + dx
            line([(x,ya(lo)),(x,ya(hi))],color,1.1)
            for y in (ya(lo),ya(hi)):
                line([(x-2.25,y),(x+2.25,y)],color,1.05)
            mark(x,ya(mean),symbol,color,2.35)
    line([(59,ya(left[0][2])),(78,ya(left[0][2]))], INK, .7)
    label(82,ya(left[0][2]),f"{left[0][3]} of 100 fits harmful",9.6,"Bold",align="left")
    label(158,ya(1)-7.5,"On-policy",9.3,color=GRAY)

    xb = lambda k: 305 + 175 * (k-3) / 7
    yb = lambda v: BOTTOM - (v-.83) * (BOTTOM - TOP) / .21
    axes(296,491,yb,[.85,.90,.95,1],[(xb(k),k) for k,*_ in right],
         "Held-out risk ratio","Block length",2)
    line([(xb(k),yb(v)) for k,v,_,_ in right],BLUE,1.7)
    line([(xb(k),yb(g)) for k,_,g,_ in right[:2]],RUST,1.65)
    line([(xb(k),yb(g)) for k,_,g,_ in right[1:]],RUST,1.25,(4,2.6))
    for k,value,gradient,count in right:
        mark(xb(k),yb(value),"circle",BLUE,3.15)
        mark(xb(k),yb(gradient),"square",RUST,2.85,count==0)
    label(302,yb(1)-8.5,"On-policy",9.3,color=GRAY,align="left")
    label(451,49.5,"All 20 fell back",9.6,"Bold",align="right")
    line([(455,49.5),(464,49.5),(476,yb(1)-4)], INK, .7)
    label(xb(5),yb(right[1][1])+11.5,f"{right[1][1]:.3f}",9.5,"Bold",BLUE)
    label(xb(5),yb(right[1][2])-13.8,f"{right[1][2]:.3f}",9.5,"Bold",RUST)
    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPO / "results")
    parser.add_argument("--output", type=Path, default=(REPO/"figures" if HERE.name == "scripts" else HERE) / "robust_bpo_results.pdf")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw(args.output, *read_series(args.results))
    print(args.output)
