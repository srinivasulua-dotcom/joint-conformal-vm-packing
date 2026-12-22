"""Editable architecture figure for Paper 2 (PowerPoint, native shapes and text)."""
import sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE
from pptx.oxml.ns import qn
from lxml import etree

OUT = sys.argv[1]
FONT = "Arial"
C = lambda h: RGBColor.from_string(h)  # noqa: E731
DARK, GREY, BLUE, BLUEF, ORANGE = C("222222"), C("555555"), C("1F4E79"), C("DCE8F5"), C("9A4A0B")

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.33), Inches(5.55)
sl = prs.slides.add_slide(prs.slide_layouts[6])


def text(tf, runs, size, align=PP_ALIGN.CENTER):
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    first = True
    for line in runs:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        for t, bold, col in line:
            r = p.add_run()
            r.text = t
            r.font.name, r.font.size, r.font.bold = FONT, Pt(size), bold
            r.font.color.rgb = col or DARK


def band(y, h, fill, label, col):
    s = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.15), Inches(y), Inches(13.03), Inches(h))
    s.adjustments[0] = 0.04
    s.fill.solid(); s.fill.fore_color.rgb = C(fill); s.line.fill.background()
    s.shadow.inherit = False
    t = sl.shapes.add_textbox(Inches(0.3), Inches(y + 0.05), Inches(12.5), Inches(0.4))
    text(t.text_frame, [[(label, True, col)]], 14, PP_ALIGN.LEFT)


def box(col, y, num, title, body, key=False):
    x = 0.4 + col * 2.58
    s = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(2.2), Inches(1.5))
    s.adjustments[0] = 0.08
    s.shadow.inherit = False
    s.fill.solid(); s.fill.fore_color.rgb = BLUEF if key else C("FFFFFF")
    s.line.color.rgb = BLUE if key else GREY
    s.line.width = Pt(2.25 if key else 1.25)
    tf = s.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    text(tf, [[(title, True, BLUE if key else DARK)]] + [[(b, False, None)] for b in body], 13)
    for p in tf.paragraphs[1:]:
        for r in p.runs:
            r.font.size = Pt(12.5)
    tf.paragraphs[0].space_after = Pt(4)
    c = sl.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - 0.14), Inches(y - 0.14), Inches(0.4), Inches(0.4))
    c.shadow.inherit = False
    c.fill.solid(); c.fill.fore_color.rgb = BLUE if key else GREY; c.line.fill.background()
    c.text_frame.margin_left = c.text_frame.margin_right = c.text_frame.margin_top = c.text_frame.margin_bottom = 0
    c.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    text(c.text_frame, [[(str(num), True, C("FFFFFF"))]], 10.5)
    return s


def arrow(a, ai, b, bi, dashed=False, elbow=False, col=None):
    k = sl.shapes.add_connector(MSO_CONNECTOR.ELBOW if elbow else MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
    k.begin_connect(a, ai); k.end_connect(b, bi)
    k.line.color.rgb = col or C("333333")
    k.line.width = Pt(1.75)
    if dashed:
        k.line.dash_style = MSO_LINE.DASH
    ln = k.line._get_or_add_ln()
    te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")
    return k


def label(x, y, w, s, col=GREY, align=PP_ALIGN.LEFT, italic=True):
    t = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.35))
    text(t.text_frame, [[(s, False, col)]], 12, align)
    for r in t.text_frame.paragraphs[0].runs:
        r.font.italic = italic


band(0.15, 2.3, "EEF3F9", "Calibration: once per calibration day, on hosts placed by the deployed procedure; online update after each epoch", BLUE)
band(3.0, 2.4, "FBF3EA", "Placement in every hourly epoch", ORANGE)
T, B = 0.72, 3.62
a1 = box(0, T, 1, "Telemetry", ["5-min CPU and", "memory usage,", "requests per VM"])
a2 = box(1, T, 2, "Quantile forecasts", ["per-VM median mᵢʳ", "and spread sᵢʳ of", "the next-hour peak"])
a3 = box(2, T, 3, "Calibration hosts", ["calibration day placed", "by FFD or", "incrementally"])
a4 = box(3, T, 4, "Margin multiplier kʳ", ["JHC: quantile of the", "joint host score", "JHC-D: replayed", "overflow ≤ α"], key=True)
a5 = box(4, T, 5, "Online update", ["ACI, or feedback", "controller, from", "realised overflow"])
b1 = box(0, B, 6, "Forecasts", ["mᵢʳ and sᵢʳ for", "the active VMs"])
b2 = box(1, B, 7, "Host constraint", ["Σ mᵢʳ + kʳ √Σ (sᵢʳ)²", "≤ Cʳ for every", "resource r"], key=True)
b3 = box(2, B, 8, "Placement", ["re-pack (FFD), or", "keep and migrate", "on violation"])
b4 = box(3, B, 9, "Hosts run", ["realised aggregate", "peak Aₕʳ over", "the hour"])
b5 = box(4, B, 10, "Outcome", ["overflow if Aₕʳ > Cʳ", "for any r;", "hosts saved"])
for a, b in ((a1, a2), (a2, a3), (a3, a4), (b1, b2), (b2, b3), (b3, b4), (b4, b5)):
    arrow(a, 3, b, 1)
arrow(a5, 1, a4, 3, col=BLUE)
arrow(a4, 2, b2, 0, elbow=True, col=BLUE)
arrow(b5, 0, a5, 2, dashed=True, col=ORANGE)
label(8.55, 2.5, 3.15, "realised overflow", ORANGE, PP_ALIGN.RIGHT)
label(5.2, 2.5, 3.2, "multiplier kʳ for the epoch", BLUE)
prs.save(OUT)
print("saved", OUT)
