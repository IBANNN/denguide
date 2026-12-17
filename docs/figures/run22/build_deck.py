"""Fill the new slides of the Denguide Report 3 deck with native charts (python-pptx)."""
import copy
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_AXIS_CROSSES
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt, Emu

SRC, OUT = "stage1.pptx", "Denguide_Progress_Report4_Evaluation_Charts.pptx"
INK, MUTED, GRID = RGBColor(0x1B, 0x2A, 0x22), RGBColor(0x5F, 0x6B, 0x66), RGBColor(0xDD, 0xE5, 0xE0)
COL = {"Qwen3-8B": "1F7A4D", "Gemma 4 26B": "E8962E", "Llama 3.3 70B": "3B6FB6", "Target": "C3CCC7",
       "Live app": "8A8F8C", "Run 16": "1F7A4D", "Run 18": "E8962E", "Run 19": "3B6FB6",
       "Run 08": "8A8F8C", "Run 21 pick": "1F7A4D", "Exploratory": "3B6FB6"}
MODELS = ["Qwen3-8B", "Gemma 4 26B", "Llama 3.3 70B"]

prs = Presentation(SRC)
S = prs.slides
card_src = S[6]                         # "E · Runs 14–16" slide: card styles
mixed_src = S[4]                        # "C · Runs 09–11" slide: orange "Mixed" status icon


def shp(slide, name, nth=0):
    return [s for s in slide.shapes if s.name == name][nth]


def set_text(shape, text):
    """Replace text keeping the first run's formatting; '\n' starts a new paragraph with the same style."""
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    for p in list(tf.paragraphs[1:]):
        p._p.getparent().remove(p._p)
    for r in list(p0.runs[1:]):
        r._r.getparent().remove(r._r)
    lines = text.split("\n")
    p0.runs[0].text = lines[0]
    for line in lines[1:]:
        newp = copy.deepcopy(p0._p)
        tf._txBody.append(newp)
        tf.paragraphs[-1].runs[0].text = line


def remove(shape):
    shape._element.getparent().remove(shape._element)


def clone_from(src_slide, name, dst_slide, left=None, top=None, width=None, height=None):
    el = copy.deepcopy(shp(src_slide, name)._element)
    dst_slide.shapes._spTree.append(el)
    new = dst_slide.shapes[-1]
    for attr, v in (("left", left), ("top", top), ("width", width), ("height", height)):
        if v is not None:
            setattr(new, attr, Inches(v))
    return new


def takeaway(slide, head, body, left=9.25, top=1.45, width=3.45, height=4.75):
    clone_from(card_src, "card-0", slide, left, top, width, height)
    h = clone_from(card_src, "card-head-0", slide, left + 0.25, top + 0.2, width - 0.5, 0.5)
    set_text(h, head)
    b = clone_from(card_src, "card-body-0", slide, left + 0.25, top + 0.75, width - 0.5, height - 0.95)
    set_text(b, body)


def style_chart(chart, vmin, vmax, fmt, horizontal=False, legend=True, label_size=10, major=None):
    chart.font.size = Pt(12); chart.font.name = "Calibri"; chart.font.color.rgb = MUTED
    chart.has_title = False
    if legend:
        chart.has_legend = True
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12); chart.legend.font.color.rgb = INK
    else:
        chart.has_legend = False
    va, ca = chart.value_axis, chart.category_axis
    va.minimum_scale, va.maximum_scale = vmin, vmax
    if major:
        va.major_unit = major
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = GRID
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11); va.tick_labels.number_format = ('0.0' if fmt != '0.0' and vmax <= 5 else '0');  va.tick_labels.number_format_is_linked = False
    ca.format.line.color.rgb = GRID
    ca.tick_labels.font.size = Pt(13); ca.tick_labels.font.color.rgb = INK
    if horizontal:
        ca.reverse_order = True
        ca.crosses = XL_AXIS_CROSSES.MAXIMUM
    plot = chart.plots[0]
    plot.gap_width = 60; plot.overlap = -8
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt; dl.number_format_is_linked = False
    dl.font.size = Pt(label_size); dl.font.color.rgb = INK
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for s in plot.series:
        s.format.fill.solid(); s.format.fill.fore_color.rgb = RGBColor.from_string(COL.get(s.name, "1F7A4D"))


def add_chart(slide, kind, cats, series, box, **kw):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    x, y, w, h = box
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    style_chart(gf.chart, **kw)
    return gf.chart


def chart_slide(slide, title, note, gpu=None):
    set_text(shp(slide, "slide-title"), title)
    remove(shp(slide, "table"))
    footers = [s for s in slide.shapes if s.name == "footer"]
    set_text(footers[0], note)
    if gpu is not None:
        set_text(footers[1], gpu)


GPU16 = "Run 16 on Google Colab G4 (96 GB) / A100 (80 GB). RAGAS and judge scores by Phi-4 (Microsoft), not one of the tested models."
NOTE16 = "Run 16, the same 50 unseen questions for every model. Gray bar = course target."

# ---------- slide 8: evaluation on the pipeline
s = S[7]
chart_slide(s, "Where each metric checks the pipeline",
            "Retrieval scores the passages, refusal accuracy the gate, metrics 02–05 the answer, and 06 the timing.",
            "Scored on the 50 unseen questions (Runs 08–16) and on 3 fresh test sets (Runs 17–22).")
pic = s.shapes.add_picture("charts/c11_pipeline_metrics.png", Inches(0), Inches(1.35), height=Inches(4.85))
pic.left = int((prs.slide_width - pic.width) / 2)

# ---------- slides 9-14: one category per slide
cats_specs = [
    (8, "01 Retrieval: all 4 targets met", ["Precision@K", "Recall@K", "F1-score@K", "MRR"],
     [0.60, 0.80, 0.65, 0.70], {m: [0.628, 0.837, 0.698, 0.779] for m in MODELS}, (0, 1.0), "0.000",
     "What it shows", "Every model gets the same passages, so the bars match.\nPrecision@K 0.628 clears 0.60 because only 1 or 2 passages are sent.\nMRR 0.779: the right passage is usually ranked first."),
    (9, "02 Lexical: Gemma is closest in wording", ["ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1"],
     [0.40, 0.20, 0.35], {"Qwen3-8B": [0.453, 0.295, 0.383], "Gemma 4 26B": [0.505, 0.343, 0.439], "Llama 3.3 70B": [0.488, 0.326, 0.436]},
     (0, 0.6), "0.000", "What it shows", "All three clear every ROUGE target.\nGemma 4 26B leads on all three (0.505 / 0.343 / 0.439).\nQwen3-8B paraphrases most, so it scores lowest but still passes."),
    (10, "03 Semantic: same meaning, all above 0.86", ["BERTScore Precision", "BERTScore Recall", "BERTScore F1", "Cosine similarity"],
     [0.80, 0.80, 0.80, 0.75], {"Qwen3-8B": [0.866, 0.897, 0.881, 0.897], "Gemma 4 26B": [0.881, 0.904, 0.892, 0.899], "Llama 3.3 70B": [0.884, 0.898, 0.890, 0.895]},
     (0.6, 1.0), "0.000", "What it shows", "BERTScore and E5 cosine are 0.87 to 0.90 for every model.\nAll clear the 0.80 and 0.75 targets.\nThe models differ by at most 0.02."),
    (11, "04 RAGAS: answers stick to the passages", ["Faithfulness", "Response relevancy", "Context precision", "Context recall", "Factual correctness"],
     [0.80, 0.80, 0.70, 0.80, 0.80], {"Qwen3-8B": [0.926, 0.946, 0.919, 0.870, 0.934], "Gemma 4 26B": [0.934, 0.954, 0.909, 0.886, 0.928], "Llama 3.3 70B": [0.938, 0.958, 0.916, 0.907, 0.938]},
     (0.6, 1.0), "0.000", "What it shows", "Faithfulness 0.93 to 0.94: almost every claim is in the excerpts.\nLlama 3.3 70B leads on 4 of 5.\nQwen3-8B has the best context precision (0.919)."),
    (12, "05 LLM judge: every score above 4.3 of 5", ["Correctness", "Completeness", "Relevance", "Coherence", "Hallucination-free"],
     [4, 4, 4, 4, 4], {"Qwen3-8B": [4.52, 4.38, 4.70, 4.84, 4.82], "Gemma 4 26B": [4.58, 4.44, 4.76, 4.88, 4.94], "Llama 3.3 70B": [4.62, 4.48, 4.78, 4.88, 4.94]},
     (3.0, 5.0), "0.00", "What it shows", "Phi-4 scored each answer from 1 to 5.\nLlama is best on correctness (4.62).\nGemma and Llama tie on hallucination-free (4.94).\nGaps between models are at most 0.12."),
]
for idx, title, mets, tg, vals, rng, fmt, head, body in cats_specs:
    s = S[idx]
    chart_slide(s, title, NOTE16, GPU16)
    series = [(m, vals[m]) for m in MODELS] + [("Target", tg)]
    add_chart(s, XL_CHART_TYPE.BAR_CLUSTERED, mets, series, (0.6, 1.35, 8.4, 4.9),
              vmin=rng[0], vmax=rng[1], fmt=fmt, horizontal=True)
    takeaway(s, head, body)

# ---------- slide 14: efficiency, 3 small charts (each its own unit)
s = S[13]
chart_slide(s, "06 Efficiency: all far inside the limits",
            "Gray bar = course limit: latency ≤ 15 s, speed ≥ 5 tokens/s, time to first token ≤ 3 s. Inputs about 1,170 tokens; answers 50 to 62.", GPU16)
eff = [("Response latency (s)", [1.05, 1.96, 2.59], 15, 16, "0.00"),
       ("Generation speed (tokens/s)", [53.7, 31.4, 19.0], 5, 60, "0.0"),
       ("Time to first token (s)", [0.08, 0.15, 0.61], 3, 3.2, "0.00")]
for i, (title, v, t, top, fmt) in enumerate(eff):
    x = 0.6 + i * 4.1
    tb = clone_from(card_src, "card-head-0", s, x, 1.4, 3.9, 0.45); set_text(tb, title)
    ch = add_chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, MODELS + ["Target"], [("Value", v + [t])], (x, 1.85, 3.9, 4.3),
                   vmin=0, vmax=top, fmt=fmt, legend=False, label_size=11)
    ch.category_axis.tick_labels.font.size = Pt(11)
    ser = ch.plots[0].series[0]
    for j, name in enumerate(MODELS + ["Target"]):
        pt = ser.points[j]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = RGBColor.from_string(COL[name])
    ch.plots[0].gap_width = 50

# ---------- slide 16: Run 08 -> Run 16, chart instead of four cards
s = S[15]
for n in [f"gain-{k}-{i}" for k in ("card", "head", "value", "target") for i in range(4)]:
    remove(shp(s, n))
add_chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, ["Precision@K", "Recall@K", "F1-score@K", "MRR"],
          [("Run 08", [0.407, 0.930, 0.57, 0.705]), ("Run 16", [0.628, 0.837, 0.698, 0.779]), ("Target", [0.60, 0.80, 0.65, 0.70])],
          (0.6, 1.35, 12.1, 3.45), vmin=0, vmax=1.0, fmt="0.000", major=0.2)
set_text(shp(s, "gain-note-text"), "Precision@K rose from 0.41 to 0.63 and F1 from 0.57 to 0.70; targets met went from 5 to all 24.\n"
         "Recall@K fell from 0.93 to 0.84 because we now send 1 or 2 pieces instead of 4. It is still above the 0.80 target.")

# ---------- slide 19: generalization
s = S[18]
chart_slide(s, "Does it generalize? Partly",
            "Right passage sent to the LLM. Search step only (Colab T4); answers on the fresh sets are not scored yet.",
            "Fresh sets were written after the settings were chosen: stress v1 (56), v2 (54), Taglish v3 (32). Live app = Streamlit Cloud version.")
add_chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, ["Tuning set (dev v3)", "Fresh: stress v1", "Fresh: stress v2", "Fresh: Taglish v3"],
          [("Live app", [0.818, 0.612, 0.522, 0.250]), ("Run 16", [0.818, 0.714, 0.630, 0.167]),
           ("Run 18", [0.939, 0.755, 0.696, 0.333]), ("Run 19", [0.939, 0.796, 0.717, 0.417])],
          (0.6, 1.35, 8.4, 4.9), vmin=0, vmax=1.0, fmt="0.00", major=0.2, label_size=9)
takeaway(s, "What it shows", "Every pipeline drops on questions it never saw.\nEnglish holds at 0.5 to 0.8; Taglish falls to 0.17 to 0.42.\nRun 19 is best on every fresh set, Run 18 second.\nThe live app is weakest on English.")

# ---------- slide 20: Runs 17-19 cards
s = S[19]
set_text(shp(s, "slide-title"), "F · Runs 17–19: fixing generalization")
set_text(shp(s, "status-label"), "Partly")
for n in ("icon-bg status", "icon status"):
    remove(shp(s, n))
bg = copy.deepcopy(shp(mixed_src, "icon-bg status")._element); s.shapes._spTree.append(bg)
ic = shp(mixed_src, "icon status")
s.shapes.add_picture(__import__("io").BytesIO(ic.image.blob), ic.left, ic.top, ic.width, ic.height)
set_text(shp(s, "card-body-0"), "Run 17: found the causes: 4 stale dev labels, low reranker scores for Taglish, glossary words copied from unseen questions\n"
         "Run 18: Taglish also searched in English, up to 5 passages, gate 0.12\nRun 19: Qwen2.5-3B rewrites the question")
set_text(shp(s, "card-body-1"), "Taglish v3, right passage: 0.17 → 0.33 → 0.42\nTaglish reaching the LLM: 0.46 → 0.71 → 0.88\nEnglish questions: unchanged or better")
set_text(shp(s, "card-body-2"), "Translation helps, but the translator garbles terms (\"i-admit\" → \"wear them\") and the 3B model invents facts (kulambo → ivermectin).")
set_text(shp(s, "card-body-3"), "Run 18 is in the app (branch run18). Run 19 waits for an answer-level check.")
set_text(shp(s, "footer"), "Runs 17–19 search step on Google Colab T4; settings chosen on dev v3 + stress v1, tested on stress v3 Taglish.")

# ---------- slide 21: trade-off
s = S[20]
chart_slide(s, "The trade-off: Taglish vs refusing off-topic",
            "Lowering the gate lets Taglish through, but also off-topic questions. Those now depend on the LLM refusing, which is not tested yet.",
            "Search step only, Colab T4. Off-topic = questions the guidelines do not cover (8 per set).")
panels = [("Taglish v3: passage found", [0.250, 0.167, 0.333, 0.417]),
          ("Taglish v3: off-topic refused", [0.875, 1.0, 1.0, 0.5]),
          ("Stress v2: off-topic refused", [0.375, 0.875, 0.25, 0.125])]
for i, (title, v) in enumerate(panels):
    x = 0.6 + i * 4.1
    tb = clone_from(card_src, "card-head-0", s, x, 1.4, 3.9, 0.45); set_text(tb, title)
    ch = add_chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, ["Live app", "Run 16", "Run 18", "Run 19"], [("Value", v)],
                   (x, 1.85, 3.9, 4.3), vmin=0, vmax=1.1, fmt="0.00", legend=False, label_size=11, major=0.2)
    ch.category_axis.tick_labels.font.size = Pt(11)
    for j, name in enumerate(["Live app", "Run 16", "Run 18", "Run 19"]):
        pt = ch.plots[0].series[0].points[j]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = RGBColor.from_string(COL[name])
    ch.value_axis.tick_labels.number_format = "0.0"

# ---------- slide 22: live app, Runs 20-21
s = S[21]
chart_slide(s, "G · Runs 20–21: the live app",
            "Run 21 searched only the live app's own settings (cutoff, passages sent). Tuned on dev v3 + stress v1.1, tested on stress v2 and Taglish v3.",
            "The exploratory setting was tried after one look at the test sets, so its numbers are optimistic.")
for i, (title, v) in enumerate([("Right passage found", {"Live app": [0.522, 0.250], "Run 21 pick": [0.565, 0.292], "Exploratory": [0.587, 0.375]}),
                                ("Off-topic refused at the gate", {"Live app": [0.375, 0.875], "Run 21 pick": [0.375, 0.625], "Exploratory": [0.875, 1.0]})]):
    x = 0.6 + i * 4.25
    tb = clone_from(card_src, "card-head-0", s, x, 1.4, 4.05, 0.45); set_text(tb, title)
    add_chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, ["Stress v2", "Taglish v3"], list(v.items()),
              (x, 1.85, 4.05, 4.35), vmin=0, vmax=1.1, fmt="0.00", label_size=10, major=0.2)
takeaway(s, "What it shows", "The live app is a cut-down Run 16 with no reranker: 0.82 on the tuning set, 0.52 and 0.25 on fresh sets.\n"
         "Run 21 pick: 0.59 cutoff, 1 passage. Exploratory: 0.63, 4 passages.\nNeither is a clear win. Next: host Run 18 where the reranker fits.")

# ---------- slide 24: next steps
s = S[23]
set_text(shp(s, "next-points-0"), "Runs 08–16 results and model comparison\nGeneralization, Runs 17–22\nGroq answer check before deploying Run 18")

prs.save(OUT)
print("saved", OUT)
