"""Build the Project 05 talk from the verified v1.2 summary.

Requires python-pptx, reportlab, matplotlib and Arial (or DejaVu Sans).
Run with `python scripts/build_presentation.py`. No GPU or raw ZIPs needed.
"""

import json
from pathlib import Path

from matplotlib.font_manager import FontProperties, findfont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/presentation"
TITLE = "Long Sequence Attention Across GPUs"
AUTHORS = "Nazmul Hasan Nazim and Shafim Bin Hassan"
REPO = "https://github.com/nazndev/long-context-attention-benchmark/tree/v1.2.0"
W, H = 960, 540
NAVY, INK, MUTED = "102A40", "142F44", "435F73"
TEAL, BLUE, RUST = "006F65", "1E5798", "AA440D"
MINT, PALE, RULE, WHITE = "74E1C6", "E4F5F1", "CFDDE4", "FFFFFF"


def fonts():
    for name in ("Arial", "DejaVu Sans"):
        try:
            for weight in ("normal", "bold"):
                path = findfont(FontProperties(family=name, weight=weight), fallback_to_default=False)
                pdfmetrics.registerFont(TTFont(weight, str(path)))
            return name
        except ValueError:
            continue
    raise RuntimeError("Arial or DejaVu Sans required")


def color(c):
    return HexColor("#" + c)


class Talk:
    """Draw the same editable shapes and type in PowerPoint and in the PDF."""

    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.font = fonts()
        self.deck = Presentation()
        self.deck.slide_width, self.deck.slide_height = Pt(W), Pt(H)
        self.deck.core_properties.title = TITLE
        self.deck.core_properties.author = AUTHORS
        self.pdf = Canvas(str(OUT / "Project05.pdf"), pagesize=(W, H))
        self.pdf.setTitle(TITLE)
        self.pdf.setAuthor(AUTHORS)
        self.notes = []

    def box(self, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE):
        obj = self.slide.shapes.add_shape(shape, Pt(x), Pt(y), Pt(w), Pt(h))
        obj.fill.solid()
        obj.fill.fore_color.rgb = RGBColor.from_string(fill)
        obj.line.fill.background()
        obj.shadow.inherit = False
        self.pdf.setFillColor(color(fill))
        if shape == MSO_SHAPE.OVAL:
            self.pdf.ellipse(x, H-y-h, x+w, H-y, stroke=0, fill=1)
        else:
            self.pdf.rect(x, H-y-h, w, h, stroke=0, fill=1)

    def line(self, x, y, u, v, fill=RULE, width=1):
        obj = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x), Pt(y), Pt(u), Pt(v))
        obj.line.width = Pt(width)
        obj.line.color.rgb = RGBColor.from_string(fill)
        obj.shadow.inherit = False
        self.pdf.setStrokeColor(color(fill))
        self.pdf.setLineWidth(width)
        self.pdf.line(x, H-y, u, H-v)

    def text(self, x, y, w, text, size=18, fill=INK, bold=False, align="left", url=None):
        weight = "bold" if bold else "normal"
        longest = max(pdfmetrics.stringWidth(s, weight, size) for s in text.split("\n"))
        if longest > w * .98:
            size = round(size * w * .98 / longest, 1)
        if size < 11:
            raise ValueError(f"Text too small: {text}")
        for i, s in enumerate(text.split("\n")):
            top = y + i * size * 1.24
            obj = self.slide.shapes.add_textbox(Pt(x), Pt(top), Pt(w), Pt(size * 1.23))
            tf = obj.text_frame
            tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = 0
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf.auto_size = MSO_AUTO_SIZE.NONE
            tf.word_wrap = False
            p = tf.paragraphs[0]
            p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
            p.space_before = p.space_after = Pt(0)
            run = p.add_run()
            run.text = s
            run.font.name, run.font.size, run.font.bold = self.font, Pt(size), bold
            run.font.color.rgb = RGBColor.from_string(fill)
            if url:
                obj.click_action.hyperlink.address = url
                self.pdf.linkURL(url, (x, H-top-size*1.25, x+w, H-top))
            self.pdf.setFont(weight, size)
            self.pdf.setFillColor(color(fill))
            offset = (w - pdfmetrics.stringWidth(s, weight, size)) * {"left": 0, "center": .5, "right": 1}[align]
            self.pdf.drawString(x + offset, H-top-size*.96, s)

    def start(self, section, title, source, dark=False):
        if self.notes:
            self.pdf.showPage()
        self.slide = self.deck.slides.add_slide(self.deck.slide_layouts[6])
        self.box(0, 0, W, H, NAVY if dark else WHITE)
        accent, heading, muted = (MINT, WHITE, "C4D7E3") if dark else (TEAL, NAVY, MUTED)
        self.box(45, 31, 25, 4, accent)
        self.text(80, 24, 800, section.upper(), 14, accent, True)
        if title:
            self.text(45, 58, 873, title, 32, heading, True)
        self.line(45, 493, 915, 493, "39576C" if dark else RULE)
        self.text(45, 503, 795, source, 12, muted)
        self.text(840, 502, 75, f"0{len(self.notes)+1}   /   07", 13, muted, True, "right")

    def note(self, topic, seconds, script):
        self.notes.append((topic, seconds, script))
        self.slide.notes_slide.notes_text_frame.text = f"{topic} • {seconds} seconds\n\n{script}"

    def save(self):
        assert len(self.notes) == 7 and sum(n[1] for n in self.notes) == 240
        self.pdf.save()
        self.deck.save(OUT / "Project05.pptx")
        handout(self.notes)


def opening(t):
    t.start("North South University    /    CSE598.1    /    Project 05", "",
            "Instructor: Mohammad Ashrafuzzaman Khan", dark=True)
    t.text(44, 107, 587, "Long Sequence\nAttention Across GPUs", 49, WHITE, True)
    t.text(46, 254, 563, "How can sequence parallelism improve\nthe performance and scalability of\nlong-context attention across GPUs?", 25, MINT)
    t.text(46, 393, 253, "Nazmul Hasan Nazim\nShafim Bin Hassan", 18, WHITE)
    t.text(286, 393, 180, "2527369\n2616393", 18, "C4D7E3")
    for i in range(10):
        for j in range(10):
            fill = "213F55" if j > i else (MINT if i == j else "349A95")
            t.box(646+j*26, 112+i*26, 22, 22, fill)
    t.text(626, 383, 292, "Each token attends to itself\nand all earlier tokens.", 16, "C4D7E3", align="center")
    t.note("The project goal", 20,
           "Each row in this triangle is a token. It can attend to itself and every earlier token. Double the "
           "sequence length and the work roughly quadruples. We studied how splitting that work across GPUs "
           "affects speed, memory and communication.")


def methods(t):
    t.start("Work summary", "Four ways to distribute causal attention",
            "Sources: Liu et al. (2023), Li et al. (2023), Jacobs et al. (2023), Fang & Zhao (2024)")
    t.text(45, 120, 400, "LAYOUTS CHECKED ON THE CPU", 14, MUTED, True)
    for i, (name, desc) in enumerate([
        ("Ring Attention", "Each GPU passes keys and values to its neighbor."),
        ("DistFlashAttn", "Less busy GPUs compute and return partial results."),
        ("DeepSpeed Ulysses", "GPUs swap token groups for attention heads."),
        ("Unified Sequence Parallelism (USP)", "Ulysses splits heads. Ring circulates keys and values."),
    ]):
        y = 162 + i*76
        t.text(45, y, 394, name, 20, TEAL if i == 2 else NAVY, True)
        t.text(45, y+28, 395, desc, 16, MUTED)
    t.line(455, 124, 455, 457)
    t.text(478, 120, 441, "TWO-GPU BENCHMARK: DEEPSPEED ULYSSES", 14, TEAL, True, "center")
    for x, label, desc, after in [(485, "Token split", "4,096 tokens\n32 heads", False),
                                  (759, "Head split", "8,192 tokens\n16 heads", True)]:
        t.text(x, 162, 154, label, 19, NAVY, True, "center")
        for i in range(2):
            for j in range(2):
                gpu = j if after else i
                t.box(x+77*j, 204+60*i, 74, 57, TEAL if gpu else BLUE)
                t.text(x+77*j, 222+60*i, 74, f"GPU {gpu}", 15, WHITE, True, "center")
        t.text(x, 329, 154, desc, 17, NAVY, True, "center")
        t.text(x, 372, 154, "per GPU", 15, MUTED, align="center")
    t.text(640, 231, 114, "all-to-all", 16, MUTED, True, "center")
    t.line(651, 267, 743, 267, TEAL, 2.5)
    t.line(733, 260, 743, 267, TEAL, 2.5)
    t.line(733, 274, 743, 267, TEAL, 2.5)
    t.text(478, 410, 441, "After the exchange, each GPU processes the\nfull sequence for half of the attention heads.", 17, MUTED, align="center")
    t.note("What we built", 35,
           "We built a benchmark and checked four layouts on the CPU. Ring passes keys and values between "
           "neighbors. DistFlashAttn shares computation. USP combines Ring and Ulysses. We ran Ulysses on two "
           "GPUs. Follow the blue cells: GPU zero starts with half the tokens and all 32 heads. After the "
           "exchange, it processes all 8,192 tokens for 16 heads. A second exchange restores the output layout.")


def methodology(t, data):
    t.start("Methodology", "One vs. two Tesla T4s on the same Kaggle host",
            "Timing includes layout changes, communication and Ulysses shard validation.")
    t.text(46, 112, 870, "One causal attention layer, FP16, batch size 1, 32 heads of dimension 64, no dropout.", 19, MUTED)
    for x, num, label, sub, ink in [(46,"1 GPU","PyTorch SDPA","Scaled dot-product attention", BLUE),
                                    (506,"2 GPUs","DeepSpeed Ulysses","All-to-all exchange via NCCL", TEAL)]:
        t.text(x, 159, 140, num, 35, ink, True)
        t.text(x+148, 156, 260, label, 20, NAVY, True)
        t.text(x+148, 185, 264, sub, 16, MUTED)
    t.line(45, 233, 915, 233)
    max_err = max(r[k]["max_abs"] for r in data["ulysses_correctness"] for k in ("output", "dQ", "dK", "dV"))
    for i, (label, desc) in enumerate([
        ("Workload", "128 to 8,192 tokens at seven lengths, with and without gradients."),
        ("Timing", "Three runs per case, each with 5 warmups and 10 timed steps."),
        ("Validation", f"Ulysses outputs and gradients: maximum absolute error of {max_err:.6f} vs. FP32."),
    ]):
        y = 254+48*i
        t.text(46, y, 141, label, 18, NAVY, True)
        t.text(194, y, 720, desc, 18)
    timed = min(max(r["global_sequence_length"] for r in data["colab_measured"] if r["phase"] == phase)
                for phase in ("forward", "forward_backward"))
    checked = max(r["length"] for r in data["colab_correctness"] if r["status"] == "compared")
    t.box(45, 398, 870, 78, PALE)
    t.text(61, 408, 838, f"On Colab, one T4 completed both phases at {timed:,} tokens.", 19, TEAL, True)
    t.text(61, 441, 838, f"FP32 checks ended at {checked:,} tokens. We excluded Colab timings from the speedup calculation.", 17, INK)
    t.note("How we tested", 40,
           "On Kaggle, we kept the input fixed and compared one GPU with two. Forward computes the output. "
           "Backward adds the gradients needed for training. We timed the slower GPU on each step and took the "
           "median of three run medians. Ulysses timings include shard checks. Its outputs and gradients passed "
           f"our FP32 comparisons. A separate Colab T4 completed {timed:,} tokens. That was our longest test, "
           "not a memory limit.")


def throughput(t, rows):
    t.start("Results   /   throughput", "When does a second GPU make causal attention faster?",
            "Speedup = two-GPU median throughput / one-GPU median throughput. Parallel efficiency = speedup / 2.")
    gain = rows["forward_backward"][-2]["speedup"] - 1
    gain_long = rows["forward_backward"][-1]["speedup"] - 1
    t.text(45, 111, 877, f"With gradients, the second T4 raised median throughput by {gain:.1%} at 4,096 tokens and {gain_long:.1%} at 8,192.", 19, MUTED)
    t.text(46, 156, 490, "SPEEDUP RELATIVE TO ONE GPU", 14, MUTED, True)
    t.text(627, 151, 285, "AT 8,192 TOKENS", 14, MUTED, True)
    x = lambda i: 96 + 79*i
    y = lambda value: 408 - 132*value
    for tick in (0, .5, 1, 1.5):
        t.text(37, y(tick)-10, 47, f"{tick:g}×", 15, MUTED, tick == 1, "right")
        t.line(94, y(tick), 590, y(tick), MUTED if tick == 1 else RULE, 1.6 if tick == 1 else 1)
    for i, row in enumerate(rows["forward"]):
        t.text(x(i)-35, 420, 70, f'{row["sequence_length"]:,}', 14, MUTED, align="center")
    t.text(94, 449, 475, "Sequence length (tokens)", 16, MUTED, align="center")
    for phase, ink, marker in [("forward_backward", TEAL, MSO_SHAPE.OVAL),
                               ("forward", RUST, MSO_SHAPE.RECTANGLE)]:
        points = [(x(i), y(r["speedup"])) for i,r in enumerate(rows[phase])]
        for a, b in zip(points, points[1:]):
            t.line(*a, *b, ink, 3)
        for a, b in points:
            t.box(a-4.5, b-4.5, 9, 9, ink, marker)
    for top, phase, label, ink in [(178,"forward_backward","Forward + backward",TEAL),
                                    (312,"forward","Forward only",RUST)]:
        r = rows[phase][-1]
        t.box(627, top+6, 10, 10, ink, MSO_SHAPE.OVAL if phase == "forward_backward" else MSO_SHAPE.RECTANGLE)
        t.text(645, top, 265, label, 18, ink, True)
        t.text(627, top+23, 275, f'{r["speedup"]:.3f}×', 34, ink, True)
        t.text(627, top+71, 293, f'{r["baseline_tokens_per_second"]:,.0f} to {r["ulysses_tokens_per_second"]:,.0f} tokens/s', 17)
    efficiency = rows["forward_backward"][-1]["efficiency"]
    t.text(627, 273, 288, f"{efficiency:.2%} parallel efficiency", 17, TEAL, True)
    t.text(627, 424, 286, "The forward-only run ranges\noverlapped at this length.", 16, MUTED)
    t.note("When a second GPU helped", 45,
           "The line at one means equal throughput. Follow the green curve for forward plus backward. "
           f"At 4,096 tokens the gain was just {gain:.1%}, so we would retest it. At 8,192, throughput rose from about 80,000 to "
           "122,000 tokens per second. All three Ulysses run medians exceeded all three baseline medians. "
           f"That gives {efficiency:.2%} of the ideal twofold speedup. The orange curve tells a different story: "
           "for forward alone, the two-GPU median stayed lower, although the repeat ranges overlapped at 8,192.")


def memory(t, rows):
    t.start("Results   /   memory and GPU time", "Ulysses reduced peak memory per GPU with gradients",
            "Peak allocation counts live PyTorch tensors. GPU-seconds per token = number of GPUs / tokens per second.")
    t.text(45, 111, 476, "Peak allocation per GPU (MiB)", 19, MUTED)
    series = [("baseline", "SDPA, 1 GPU", BLUE, MSO_SHAPE.RECTANGLE),
              ("ulysses", "Ulysses, 2 GPUs", TEAL, MSO_SHAPE.OVAL)]
    for i, (_,label,ink,marker) in enumerate(series):
        t.box(529+184*i, 117, 11, 11, ink, marker)
        t.text(548+184*i, 111, 179, label, 17, ink, True)
    for panel, (phase, label) in enumerate([("forward","Forward only"),("forward_backward","Forward + backward")]):
        left = 86+444*panel
        t.text(left, 150, 335, label, 19, NAVY, True)
        for tick in (0,100,200,300,400):
            y = 350 - tick*.4
            t.line(left,y,left+280,y)
            t.text(left-43, y-9, 36, str(tick), 14, MUTED, align="right")
        for index,r in enumerate(rows[phase]):
            if index % 2 == 0:
                t.text(left+46*index-33, 358, 66, f'{r["sequence_length"]:,}', 15, MUTED, align="center")
        for key,_,ink,marker in series:
            points = [(left+46*i,350-r[key+"_peak_allocated_mib"]*.4) for i,r in enumerate(rows[phase])]
            for a,b in zip(points,points[1:]):
                t.line(*a,*b,ink,2.5)
            for x,y in points:
                t.box(x-4,y-4,8,8,ink,marker)
            offset = (6 if key == "baseline" else -6) if panel == 0 else 0
            value = rows[phase][-1][key+"_peak_allocated_mib"]
            t.text(x+12,y-10+offset,82,f"{value:.0f}",17,ink,True)
    t.text(45, 380, 870, "Sequence length (tokens, doubling at each point)", 15, MUTED, align="center")
    r = rows["forward_backward"][-1]
    drop = 1-r["ulysses_peak_allocated_mib"]/r["baseline_peak_allocated_mib"]
    t.text(45, 416, 414, "At 8,192 tokens, the higher Ulysses peak\nincluded an unused 16 MiB gradient tensor.", 17, INK, True)
    t.text(489, 416, 426, f'At 8,192 tokens, Ulysses used {drop:.1%} less memory\nper GPU but {2/r["speedup"]-1:.1%} more GPU-seconds per token.', 17, TEAL, True)
    t.note("Memory and resource cost", 35,
           "On the right, at 8,192 tokens, the peak fell from 354 to 241 MiB per GPU with gradients. "
           "Two GPUs finished sooner, but together they used about 32 percent more GPU time per token. "
           "On the left, forward alone used more memory with Ulysses. An unused gradient tensor accounts for "
           "16 MiB of storage, so we cannot attribute the whole gap to communication.")


def imbalance(t, stats):
    t.start("Analysis   /   causal imbalance", "Zigzag placement balances causal pair counts",
            "Each bar represents a logical worker (rank). Max / mean compares the busiest worker with the average.")
    t.text(45, 112, 870, "Zigzag assigns early and late tokens to the same worker to balance the number of pairs.", 19, MUTED)
    t.text(45, 145, 870, "Calculated query–key pairs per rank for 1,024 tokens, eight ranks and one head", 16, INK, True)
    ceiling = 125000
    scale = 165 / ceiling
    for i,(kind,title,ink) in enumerate([("contiguous","Contiguous",BLUE),("zigzag","Zigzag",TEAL)]):
        x = 96 + 447*i
        values = stats[f"ring_{kind}_pairs"]
        ratio = max(values)/(sum(values)/len(values))
        t.text(x, 182, 161, title, 20, ink, True)
        t.text(x+161, 185, 199, f"Max / mean: {ratio:.3f}×", 16, INK, True, "right")
        for tick in (0, 50000, 100000):
            y = 395-tick*scale
            t.text(x-60, y-9, 54, f"{tick:,}", 13, MUTED, align="right")
            t.line(x, y, x+360, y, RULE if tick else MUTED)
        for j,v in enumerate(values):
            h = v*scale
            t.box(x+6+j*45, 395-h, 33, h, ink)
            t.text(x+6+j*45, 401, 33, str(j), 15, MUTED, align="center")
        desc = f"{min(values):,} to {max(values):,} pairs" if not i else f"{values[0]:,} pairs on every rank"
        t.text(x, 438, 360, desc, 18, ink, True, "center")
    t.note("Why placement matters", 30,
           "This is a calculation. Each bar represents one worker. With consecutive tokens, the busiest worker "
           "has almost twice the average number of pairs. Zigzag pairs the first token with the last: one key "
           "plus 1,024. The next pair has two plus 1,023. The sum stays constant. Equal pair counts do not "
           "guarantee equal GPU times.")


def closing(t):
    t.start("Decision guide and future work", "When to use one T4 and when to use two",
            "North South University    /    CSE598.1    /    Project 05", dark=True)
    t.text(45, 112, 870, "FOR HIGHER MEDIAN THROUGHPUT ON THIS HOST", 14, MINT, True)
    for i, (length, advice) in enumerate([
        ("128–2,048 tokens", "Use one GPU for both phases."),
        ("4,096 tokens", "Start with one GPU. Retest the 2.7% gain with gradients."),
        ("8,192 tokens", "Use one GPU for forward alone and two for forward + backward."),
    ]):
        t.text(45, 146+39*i, 190, length, 19, WHITE, True)
        t.text(244, 146+39*i, 672, advice, 19, WHITE)
    t.line(45, 269, 914, 269, "446075")
    t.text(45, 287, 866, "NEXT EXPERIMENTS ON MULTI-GPU SERVERS", 14, MINT, True)
    for i, (label, desc) in enumerate([
        ("Memory limits", "Test Ring, DistFlashAttn and Ulysses to capacity on 2, 4 and 8 GPUs."),
        ("Hybrid USP", "Add USP at 4 and 8 GPUs and time both token layouts per rank."),
        ("Network", "Compare one PCIe server with two servers over 100 Gb/s Ethernet."),
        ("Profiling", "Use Nsight Systems to measure overlap between NCCL and attention."),
    ]):
        t.text(45, 317+33*i, 174, label, 18, WHITE, True)
        t.text(224, 317+33*i, 690, desc, 18, "D8E7EF")
    t.text(46, 458, 860, "Code and report: github.com/nazndev/long-context-attention-benchmark", 15, MINT, url=REPO)
    t.note("Recommendation and next experiments", 35,
           "Through 2,048 tokens, one T4 led in both cases. At 4,096 we would repeat the test before adding "
           "a GPU. Next, we want to compare all four methods and use Nsight Systems to measure how much "
           "communication overlaps with computation. Our clearest gain came at 8,192 tokens: two T4s delivered "
           "about 52 percent higher throughput with gradients. For forward alone, one T4 had the higher median.")


def handout(notes):
    pdf = Canvas(str(OUT / "Speaker_notes_and_QA.pdf"), pagesize=A4)
    pdf.setTitle(TITLE + " | Speaker notes and Q&A")
    pdf.setAuthor(AUTHORS)
    width, height = A4
    questions = [
        ("Which methods did you measure on GPUs, and why?",
         "We timed SDPA and Ulysses. Our Ring kernel requires compute capability 8.0 or newer; a T4 has 7.5. Hybrid USP needs at least four GPUs (2 × 2). The LightSeq revision we reviewed lacked a license file, so we needed approval to run DistFlashAttn."),
        ("Why might the second GPU help more with gradients?",
         "The extra computation in backward may offset the cost of splitting the work. Backward also adds communication. We need traces or controlled tests to distinguish those effects."),
        ("How reliable is the 2.7% gain at 4,096 tokens?",
         "We had three runs per case. The lowest Ulysses run median beat the highest baseline median by just 0.19% with gradients. We would randomize the run order across sessions and test more lengths near 4,096."),
        ("How do you calculate speedup and efficiency?",
         "122,105 / 80,389 = 1.519×. Divide the unrounded speedup by two for 75.95% parallel efficiency. Two GPUs use 2 / 1.518926 = 1.317 times the GPU-seconds per token. This is not energy or price."),
        ("What did you control, and what could still affect the comparison?",
         "We matched the host, global shape, precision and inputs. Ulysses also checked shard sizes during timing. We verified the baseline kernel at the actual shape but probed Ulysses on a small tensor. We would verify both kernels and time validation separately."),
        ("Did you validate the longest runs or reach a memory limit?",
         "Ulysses passed output, gradient and causality checks through 8,192 tokens. The Kaggle baseline reached 16,384 without a separate FP32 record. Colab reached 32,768 but had FP32 checks through 2,048. Neither host ran out of memory."),
        ("Does zigzag guarantee that every GPU finishes together?",
         "No. At 1,024 tokens and eight ranks, each rank owns 65,600 valid pairs per head. Masked tiles and transfers can still take different amounts of time. Compare per-rank GPU traces to test this."),
        ("Would Ring and Ulysses send the same amount of data?",
         "At 8,192 tokens on two GPUs, the forward model predicts 32 MiB sent per rank for each method. It excludes metadata and protocol overhead. Equal payloads do not imply equal latency. Ring was not timed."),
        ("How would you test the effect of the network?",
         "Keep GPU count, model and workload fixed. Verify the PCIe topology and 100 Gb/s Ethernet link. Compare throughput and per-GPU memory. In separate Nsight Systems traces, divide the time when NCCL and attention kernels overlap by total NCCL time per GPU."),
        ("What did you contribute beyond running a library?",
         "We built a common input generator, checked layouts on the CPU, validated distributed outputs and gradients, and wrote an archive verifier. We showed how the choice of GPU count changes with sequence length and the need for gradients."),
    ]
    elapsed = 0
    talk = []
    for i,(title,seconds,body) in enumerate(notes, 1):
        end = elapsed + seconds
        talk.append((f"{elapsed//60}:{elapsed%60:02d}–{end//60}:{end%60:02d}   /   {i}. {title}", body))
        elapsed = end
    for page, (name, blocks) in enumerate([("Four-minute speaking script", talk), ("Questions to prepare for", questions)], 1):
        pdf.setFillColor(color(TEAL))
        pdf.setFont("bold", 11)
        pdf.drawString(38, height-39, "CSE598.1    /    PROJECT 05    •    " + TITLE.upper())
        pdf.setFillColor(color(NAVY))
        pdf.setFont("bold", 23)
        pdf.drawString(38, height-74, name)
        y = height-108
        for heading, body in blocks:
            pdf.setFillColor(color(TEAL))
            pdf.setFont("bold", 12)
            pdf.drawString(38, y, heading)
            y -= 17
            pdf.setFillColor(color(INK))
            pdf.setFont("normal", 11)
            for line in simpleSplit(body, "normal", 11, width-76):
                pdf.drawString(38, y, line)
                y -= 13.6
            y -= 13 if page == 1 else 9
        assert y > 25, (page,y)
        pdf.setFillColor(color(MUTED))
        pdf.setFont("normal", 10)
        pdf.drawString(38, 27, "Evidence in the report: Tables 1–2 (validation), 3–4 (throughput), 5 (Colab) and Figure 4 (pair counts).")
        pdf.drawRightString(width-38, 27, f"{page} / 2")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    data = json.loads((ROOT / "reports/generated/submission_analysis.json").read_text())
    rows = {phase: sorted((r for r in data["kaggle_speedup"] if r["phase"] == phase),
                          key=lambda r: r["sequence_length"]) for phase in ("forward", "forward_backward")}
    assert all([r["sequence_length"] for r in group] == [128 << n for n in range(7)] for group in rows.values())
    assert [round(rows[k][-1]["speedup"], 3) for k in rows] == [0.913, 1.519]
    t = Talk()
    opening(t)
    methods(t)
    methodology(t, data)
    throughput(t, rows)
    memory(t, rows)
    imbalance(t, data["analytical_p8_s1024"][0])
    closing(t)
    t.save()
    print(f"Saved seven slides, {sum(len(n[2].split()) for n in t.notes)} spoken words and Q&A in {OUT}")
