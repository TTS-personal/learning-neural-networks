"""
Generates the Yoruba TTS Training & Testing Documentation PDF
using ReportLab Platypus (high-level layout engine).
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, KeepTogether
)
from reportlab.platypus.flowables import Flowable
import os

# ── Output path ────────────────────────────────────────────────────────────────
OUT = r"F:\local_yor_tts_2026\Yoruba_TTS_Training_Guide.pdf"

# ── Colour palette ─────────────────────────────────────────────────────────────
BLUE    = colors.HexColor("#1d4ed8")
LBLUE   = colors.HexColor("#3b82f6")
GREEN   = colors.HexColor("#16a34a")
PURPLE  = colors.HexColor("#7c3aed")
ORANGE  = colors.HexColor("#d97706")
PINK    = colors.HexColor("#db2777")
RED     = colors.HexColor("#dc2626")
DARK    = colors.HexColor("#0f172a")
GREY    = colors.HexColor("#64748b")
LGREY   = colors.HexColor("#f1f5f9")
WHITE   = colors.white
BLACK   = colors.black

# ── Styles ─────────────────────────────────────────────────────────────────────
base = getSampleStyleSheet()

def S(name, **kw):
    return ParagraphStyle(name, **kw)

Title   = S("MyTitle",   fontName="Helvetica-Bold",   fontSize=26, leading=32,
             textColor=DARK,   alignment=TA_CENTER, spaceAfter=6)
Sub     = S("MySub",     fontName="Helvetica",        fontSize=13, leading=18,
             textColor=GREY,   alignment=TA_CENTER, spaceAfter=24)
H1      = S("H1",        fontName="Helvetica-Bold",   fontSize=16, leading=22,
             textColor=BLUE,   spaceBefore=18, spaceAfter=6)
H2      = S("H2",        fontName="Helvetica-Bold",   fontSize=13, leading=18,
             textColor=DARK,   spaceBefore=12, spaceAfter=4)
H3      = S("H3",        fontName="Helvetica-BoldOblique", fontSize=11, leading=16,
             textColor=PURPLE, spaceBefore=8,  spaceAfter=3)
Body    = S("Body",      fontName="Helvetica",        fontSize=10, leading=15,
             textColor=DARK,   spaceAfter=6,   alignment=TA_JUSTIFY)
Bullet  = S("Bullet",    fontName="Helvetica",        fontSize=10, leading=14,
             textColor=DARK,   spaceAfter=3,   leftIndent=18, firstLineIndent=-12)
Code    = S("Code",      fontName="Courier",          fontSize=8.5, leading=13,
             textColor=colors.HexColor("#1e293b"),
             backColor=LGREY,  borderPad=4,    leftIndent=12, rightIndent=12,
             spaceAfter=6)
Caption = S("Caption",   fontName="Helvetica-Oblique",fontSize=8.5, leading=12,
             textColor=GREY,   alignment=TA_CENTER, spaceAfter=8)
Note    = S("Note",      fontName="Helvetica-Oblique",fontSize=9,  leading=13,
             textColor=colors.HexColor("#475569"), spaceAfter=4)

# ── Helper: coloured section banner ───────────────────────────────────────────
class Banner(Flowable):
    def __init__(self, text, bg=BLUE, fg=WHITE, h=22):
        self.text, self.bg, self.fg, self.h = text, bg, fg, h
        self.width  = 0   # set by framework
        self.height = h + 6

    def draw(self):
        c = self.canv
        c.setFillColor(self.bg)
        c.roundRect(0, 2, self.width, self.h, 5, fill=1, stroke=0)
        c.setFillColor(self.fg)
        c.setFont("Helvetica-Bold", 11)
        c.drawCentredString(self.width / 2, 2 + self.h / 2 - 4, self.text)

# ── Helper: info box ──────────────────────────────────────────────────────────
def InfoBox(paras, colour=LBLUE):
    data = [[Paragraph(p, Body)] for p in paras]
    t = Table(data, colWidths=[15.5*cm])
    t.setStyle(TableStyle([
        ("BOX",         (0,0), (-1,-1), 1.5, colour),
        ("LEFTPADDING",  (0,0), (-1,-1), 10),
        ("RIGHTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING",   (0,0), (-1,-1), 6),
        ("BOTTOMPADDING",(0,0), (-1,-1), 6),
        ("BACKGROUND",   (0,0), (-1,-1), colors.HexColor("#f0f4ff")),
        ("ROWBACKGROUNDS",(0,0),(-1,-1), [colors.HexColor("#f0f4ff")]),
    ]))
    return t

# ── Helper: two-column comparison table ───────────────────────────────────────
def CmpTable(rows, head1, head2):
    data = [[Paragraph(f"<b>{head1}</b>", Body),
             Paragraph(f"<b>{head2}</b>", Body)]]
    for a, b in rows:
        data.append([Paragraph(a, Body), Paragraph(b, Body)])
    t = Table(data, colWidths=[7.5*cm, 7.5*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,0), DARK),
        ("TEXTCOLOR",    (0,0), (-1,0), WHITE),
        ("FONTNAME",     (0,0), (-1,0), "Helvetica-Bold"),
        ("GRID",         (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0), (-1,-1), 5),
        ("BOTTOMPADDING",(0,0), (-1,-1), 5),
        ("LEFTPADDING",  (0,0), (-1,-1), 8),
    ]))
    return t

# ── Helper: neuron-layer diagram (pure ReportLab drawing) ────────────────────
class NeuronDiagram(Flowable):
    """Draws a simple feed-forward layer diagram with weights."""
    def __init__(self, layer_sizes, labels, colours, title=""):
        self.layer_sizes = layer_sizes
        self.labels      = labels
        self.colours     = colours
        self.title       = title
        self.width       = 440
        self.height      = 200

    def draw(self):
        c = self.canv
        W, H = self.width, self.height
        n_layers = len(self.layer_sizes)
        x_positions = [W * (i + 1) / (n_layers + 1) for i in range(n_layers)]
        max_n = max(self.layer_sizes)
        radius = 13

        # Store neuron centres
        centres = []
        for col, (n, x) in enumerate(zip(self.layer_sizes, x_positions)):
            col_centres = []
            spacing = (H - 40) / (n + 1)
            for row in range(n):
                y = 20 + spacing * (row + 1)
                col_centres.append((x, y))
            centres.append(col_centres)

        # Draw connections (lines between all neurons of adjacent layers)
        for col in range(len(centres) - 1):
            for x1, y1 in centres[col]:
                for x2, y2 in centres[col + 1]:
                    c.setStrokeColor(colors.HexColor("#cbd5e1"))
                    c.setLineWidth(0.5)
                    c.line(x1 + radius, y1, x2 - radius, y2)

        # Draw neurons
        for col, col_centres in enumerate(centres):
            fill_col = self.colours[col]
            for (x, y) in col_centres:
                c.setFillColor(fill_col)
                c.setStrokeColor(DARK)
                c.setLineWidth(1.2)
                c.circle(x, y, radius, fill=1)
                c.setFillColor(WHITE)
                c.setFont("Helvetica-Bold", 7)
                c.drawCentredString(x, y - 3, "∑")

        # Layer labels
        for col, (x, label) in enumerate(zip(x_positions, self.labels)):
            c.setFillColor(DARK)
            c.setFont("Helvetica-Bold", 8)
            c.drawCentredString(x, H - 10, label)
            c.setFont("Helvetica", 7)
            c.setFillColor(GREY)
            c.drawCentredString(x, 6, f"{self.layer_sizes[col]} units")

        # Title
        if self.title:
            c.setFillColor(BLUE)
            c.setFont("Helvetica-Bold", 9)
            c.drawCentredString(W / 2, H + 5, self.title)

# ── Helper: activation function diagram ──────────────────────────────────────
class ActivationDiagram(Flowable):
    def __init__(self, func_name, colour, desc, formula):
        self.func_name = func_name
        self.colour    = colour
        self.desc      = desc
        self.formula   = formula
        self.width     = 130
        self.height    = 95

    def draw(self):
        import math
        c = self.canv
        W, H = self.width, self.height
        # Box
        c.setFillColor(LGREY)
        c.setStrokeColor(self.colour)
        c.setLineWidth(1.5)
        c.roundRect(0, 0, W, H, 5, fill=1, stroke=1)
        # Title
        c.setFillColor(self.colour)
        c.setFont("Helvetica-Bold", 10)
        c.drawCentredString(W/2, H-14, self.func_name)
        # Formula
        c.setFillColor(DARK)
        c.setFont("Courier", 7.5)
        c.drawCentredString(W/2, H-26, self.formula)
        # Axes
        ax, ay = 15, 18
        aw, ah = W-20, H-42
        c.setStrokeColor(GREY)
        c.setLineWidth(0.7)
        c.line(ax, ay + ah//2, ax+aw, ay+ah//2)  # x-axis
        c.line(ax + aw//2, ay, ax+aw//2, ay+ah)  # y-axis
        # Curve
        c.setStrokeColor(self.colour)
        c.setLineWidth(1.8)
        pts = []
        steps = 60
        for i in range(steps+1):
            xf = -3.0 + 6.0*i/steps
            if self.func_name == "ReLU":
                yf = max(0, xf)
                yf = yf / 3.0
            elif self.func_name == "Sigmoid":
                yf = 1.0/(1.0+math.exp(-xf)) - 0.5
            elif self.func_name == "Softmax":
                yf = math.exp(xf)/(math.exp(-2)+math.exp(0)+math.exp(xf)+math.exp(2)) - 0.1
            elif self.func_name == "Tanh":
                yf = math.tanh(xf) * 0.5
            px = ax + (xf+3)/6 * aw
            py = ay + ah//2 + yf * ah * 0.85
            pts.append((px, py))
        p = c.beginPath()
        p.moveTo(*pts[0])
        for px, py in pts[1:]:
            p.lineTo(px, py)
        c.drawPath(p, stroke=1, fill=0)
        # Description
        c.setFillColor(DARK)
        c.setFont("Helvetica", 7)
        c.drawCentredString(W/2, 5, self.desc)


# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT CONTENT
# ══════════════════════════════════════════════════════════════════════════════

def build_story():
    story = []
    sp = lambda n=1: Spacer(1, n*6)
    hr = lambda: HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#e2e8f0"), spaceAfter=6)

    # ── COVER PAGE ────────────────────────────────────────────────────────────
    story += [
        Spacer(1, 2*cm),
        Paragraph("YORUBA TEXT-TO-SPEECH", Title),
        Paragraph("Neural Network Training &amp; Testing Guide", Sub),
        HRFlowable(width="60%", thickness=2, color=BLUE, spaceBefore=4, spaceAfter=12),
        Paragraph(
            "A complete technical reference covering architecture, forward propagation, "
            "backpropagation, loss functions, GPU training, and evaluation metrics for the "
            "Yoruba TTS system built from scratch using NumPy / CuPy.",
            S("CoverBody", fontName="Helvetica", fontSize=11, leading=17,
              textColor=GREY, alignment=TA_CENTER, spaceAfter=24)
        ),
        Spacer(1, 1*cm),
    ]

    # Dataset overview table
    ds_data = [
        [Paragraph("<b>Property</b>", Body), Paragraph("<b>Value</b>", Body)],
        [Paragraph("Dataset",      Body), Paragraph("Common Voice Yoruba",         Body)],
        [Paragraph("Samples",      Body), Paragraph("3,077 WAV + transcript pairs",Body)],
        [Paragraph("Sample Rate",  Body), Paragraph("22,050 Hz mono",              Body)],
        [Paragraph("Mel Bands",    Body), Paragraph("80",                           Body)],
        [Paragraph("Vocabulary",   Body), Paragraph("~200 tokens (chars + digraphs + emotions)", Body)],
        [Paragraph("Train / Val",  Body), Paragraph("90% / 10%  (2,769 / 308)",    Body)],
    ]
    ds_table = Table(ds_data, colWidths=[5*cm, 10*cm])
    ds_table.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 8),
    ]))
    story += [ds_table, sp(3), PageBreak()]

    # ── SECTION 1: OVERVIEW ──────────────────────────────────────────────────
    story += [
        Banner("SECTION 1 — SYSTEM OVERVIEW", bg=DARK),
        sp(), hr(),
        Paragraph("1.1  What is Text-to-Speech?", H1),
        Paragraph(
            "Text-to-Speech (TTS) is the task of converting written text into natural spoken audio. "
            "The Yoruba TTS system you have built is a <b>sequence-to-sequence neural network</b> that "
            "reads a string of Yoruba characters and produces an 80-band mel-spectrogram, which is then "
            "converted to a WAV audio file using the Griffin-Lim vocoder algorithm.", Body),
        Paragraph(
            "Yoruba is a tonal language spoken by over 45 million people, primarily in Nigeria. "
            "It has three lexical tones — <b>high (´), mid (unmarked), and low (`)</b> — and special "
            "under-dot letters (ọ, ẹ, ṣ) that change vowel quality. The model must learn all of these "
            "distinctions from the audio-text pairs in the dataset.", Body),
        sp(),
        Paragraph("1.2  Why Build from Scratch?", H1),
        Paragraph(
            "Most TTS systems use PyTorch or TensorFlow, which handle automatic differentiation "
            "(computing gradients) behind the scenes. This system implements every layer — "
            "Linear, Conv1D, LSTMCell, BatchNorm, Dropout — in pure NumPy/CuPy. This means:", Body),
    ]
    for pt in [
        "• <b>Every weight matrix</b> is a plain NumPy array that you can inspect directly.",
        "• <b>Every gradient</b> is computed by a hand-coded .backward() method using the chain rule.",
        "• <b>GPU acceleration</b> is achieved by swapping NumPy for CuPy — a CUDA-backed array library "
          "with the same API. The rest of the code is unchanged.",
    ]:
        story.append(Paragraph(pt, Bullet))
    story += [sp(), PageBreak()]

    # ── SECTION 2: NEURAL NETWORK ARCHITECTURE ───────────────────────────────
    story += [
        Banner("SECTION 2 — NEURAL NETWORK ARCHITECTURE", bg=BLUE),
        sp(), hr(),
        Paragraph("2.1  High-Level Architecture", H1),
        Paragraph(
            "The model follows the <b>Tacotron-2</b> architecture, adapted for Yoruba with explicit "
            "tone and emotion conditioning. It consists of three major components:", Body),
    ]

    arch_data = [
        [Paragraph("<b>Component</b>", Body),
         Paragraph("<b>Role</b>",      Body),
         Paragraph("<b>Output shape</b>", Body)],
        [Paragraph("Encoder",   Body),
         Paragraph("Converts text to a rich sequence of hidden representations", Body),
         Paragraph("(B, L, 1024)", Body)],
        [Paragraph("Attention", Body),
         Paragraph("Learns which part of the text to focus on at each audio frame", Body),
         Paragraph("(B, 1024)  context", Body)],
        [Paragraph("Decoder",   Body),
         Paragraph("Generates mel-spectrogram frames one at a time, autoregressively", Body),
         Paragraph("(B, 80, T)", Body)],
        [Paragraph("PostNet",   Body),
         Paragraph("Refines the decoder mel with a residual convolutional correction", Body),
         Paragraph("(B, 80, T)", Body)],
    ]
    arch_table = Table(arch_data, colWidths=[2.8*cm, 8.5*cm, 3.5*cm])
    arch_table.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 8),
        ("VALIGN",       (0,0),(-1,-1), "MIDDLE"),
    ]))
    story += [arch_table, sp(2)]

    # Neuron diagram
    story += [
        Paragraph("2.2  Neurons and Connections", H1),
        Paragraph(
            "Every layer is a set of <b>neurons</b> (circles below). Each neuron receives weighted "
            "inputs from every neuron in the previous layer, sums them, adds a bias, and passes "
            "the result through an <b>activation function</b>. The diagram below shows three "
            "layers with 4 → 6 → 3 neurons:", Body),
        sp(),
        NeuronDiagram(
            layer_sizes=[4, 6, 3],
            labels=["Input", "Hidden", "Output"],
            colours=[LBLUE, GREEN, PURPLE],
            title="Simple feed-forward network (each line = one learned weight)"
        ),
        sp(2),
        Paragraph(
            "In your TTS model the same principle applies at much larger scale. "
            "The encoder hidden state has <b>1,024 neurons</b>, the decoder LSTM has "
            "<b>1,536 neurons per layer × 3 layers</b>, and the character embedding "
            "has <b>768 neurons</b>.", Body),
        sp(),
    ]

    # Activation functions
    story += [
        Paragraph("2.3  Activation Functions", H1),
        Paragraph(
            "Without activations, stacking linear layers collapses to a single linear transformation "
            "and the network cannot learn complex patterns. Activations introduce non-linearity:", Body),
        sp(),
    ]

    act_data = [[
        ActivationDiagram("ReLU",    RED,    "Conv, PreNet",    "max(0, x)"),
        ActivationDiagram("Sigmoid", GREEN,  "Gates, stop",     "1/(1+e^-x)"),
        ActivationDiagram("Softmax", PURPLE, "Attention",       "e^xi / sum(e^xj)"),
        ActivationDiagram("Tanh",    ORANGE, "PostNet, LSTM",   "tanh(x)"),
    ]]
    act_table = Table(act_data, colWidths=[3.75*cm]*4)
    act_table.setStyle(TableStyle([
        ("TOPPADDING",    (0,0),(-1,-1), 4),
        ("BOTTOMPADDING", (0,0),(-1,-1), 4),
        ("LEFTPADDING",   (0,0),(-1,-1), 3),
        ("RIGHTPADDING",  (0,0),(-1,-1), 3),
    ]))
    story += [act_table, sp(2)]

    act_detail = [
        ["<b>Activation</b>", "<b>Formula</b>", "<b>Used where</b>", "<b>Why</b>"],
        ["ReLU",    "max(0, x)",                  "Encoder Conv, Decoder PreNet, mel projection",
         "Fast, prevents vanishing gradient for positive values"],
        ["Sigmoid", "1 / (1 + e<super>-x</super>)","LSTM input/forget/output gates, stop token",
         "Squashes to (0,1) — perfect for probabilities and gates"],
        ["Softmax", "e<super>xi</super> / &sum;e<super>xj</super>", "Attention weight distribution",
         "Makes all attention weights sum to 1.0 — a proper probability distribution"],
        ["Tanh",    "tanh(x)",                    "LSTM cell state, PostNet convolutions",
         "Squashes to (-1,1), zero-centred — good for cell states"],
    ]
    act_rows = [[Paragraph(c, Body) for c in row] for row in act_detail]
    act_tbl2 = Table(act_rows, colWidths=[2.2*cm, 3.5*cm, 5*cm, 4.1*cm])
    act_tbl2.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",       (0,0),(-1,-1), "TOP"),
    ]))
    story += [act_tbl2, sp(2), PageBreak()]

    # Encoder detail
    story += [
        Banner("SECTION 2 (continued) — ENCODER DETAIL", bg=BLUE),
        sp(),
        Paragraph("2.4  Encoder", H1),
        Paragraph(
            "The encoder transforms an integer sequence of Yoruba characters into a continuous "
            "matrix of hidden vectors that the decoder can attend over.", Body),
    ]

    enc_data = [
        ["<b>Step</b>", "<b>Operation</b>", "<b>Dimensions</b>", "<b>Activation</b>"],
        ["1", "Character Embedding lookup", "(B, L) → (B, L, 768)", "—"],
        ["2", "Tone Embedding lookup",       "(B, L) → (B, L, 128)", "—"],
        ["3", "Concatenate + Linear project","(B, L, 896) → (B, L, 768)", "ReLU"],
        ["4", "Conv1D layer 1 (k=5, ch=768)", "(B, 768, L) → same",  "ReLU + BatchNorm"],
        ["5", "Conv1D layer 2",               "same",                  "ReLU + BatchNorm"],
        ["6", "Conv1D layer 3",               "same",                  "ReLU + BatchNorm"],
        ["7", "Conv1D layer 4",               "same",                  "ReLU + BatchNorm"],
        ["8", "Conv1D layer 5",               "same",                  "ReLU + BatchNorm"],
        ["9", "BiLSTM forward direction",     "(B, L, 768) → (B, L, 512)", "sigmoid + tanh"],
        ["10","BiLSTM backward direction",    "(B, L, 768) → (B, L, 512)", "sigmoid + tanh"],
        ["11","Concatenate fwd + bwd",        "(B, L, 512×2) → (B, L, 1024)", "—"],
    ]
    enc_rows = [[Paragraph(c, Body) for c in row] for row in enc_data]
    enc_tbl = Table(enc_rows, colWidths=[0.8*cm, 5*cm, 5.2*cm, 3.8*cm])
    enc_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",       (0,0),(-1,-1), "MIDDLE"),
    ]))
    story += [enc_tbl, sp(2)]

    story += [
        Paragraph("2.5  LSTM Cell — How It Works", H2),
        Paragraph(
            "An LSTM (Long Short-Term Memory) cell is a special neuron that has <b>memory</b>. "
            "It maintains two state vectors: the <b>hidden state h</b> (short-term memory) and "
            "the <b>cell state c</b> (long-term memory). At every time step it decides:", Body),
    ]
    for pt in [
        "• <b>Forget gate (f)</b>  — sigmoid: how much of the old cell state to keep",
        "• <b>Input gate (i)</b>   — sigmoid: how much new information to write",
        "• <b>Cell gate (g)</b>    — tanh: what new information to write",
        "• <b>Output gate (o)</b>  — sigmoid: what to expose as the hidden state",
    ]:
        story.append(Paragraph(pt, Bullet))
    story += [
        sp(),
        Paragraph("Combined update equations:", H3),
        Paragraph("[i, f, g, o] = linear([x, h_prev])  →  apply activations", Code),
        Paragraph("c_next = sigmoid(f) * c_prev  +  sigmoid(i) * tanh(g)", Code),
        Paragraph("h_next = sigmoid(o) * tanh(c_next)", Code),
        sp(),
        Paragraph(
            "The Yoruba encoder uses a <b>bidirectional</b> LSTM: one reads left-to-right "
            "(understanding context from preceding characters), the other reads right-to-left "
            "(understanding context from following characters). Their hidden states are concatenated "
            "to give each position a 1024-dimensional representation aware of full context.", Body),
        sp(2), PageBreak(),
    ]

    # Attention
    story += [
        Banner("SECTION 2 (continued) — ATTENTION & DECODER", bg=PURPLE),
        sp(),
        Paragraph("2.6  Location-Sensitive Attention", H1),
        Paragraph(
            "The attention mechanism solves the alignment problem: <i>at audio frame t, which "
            "character(s) should the decoder focus on?</i>  It produces a soft probability "
            "distribution (the <b>attention weights &alpha;</b>) over all encoder positions, "
            "then computes a weighted sum called the <b>context vector</b>.", Body),
        Paragraph("The attention energy at each encoder position j is:", H3),
        Paragraph("energy_j = V * tanh( W_q*query + W_k*key_j + W_loc*location_j )", Code),
        Paragraph("attention_weights = softmax( energy )     ← softmax activation", Code),
        Paragraph("context = sum_j( attention_weights_j * encoder_output_j )", Code),
        sp(),
        Paragraph("Where:", H3),
    ]
    attn_detail = [
        ["<b>Term</b>", "<b>Shape</b>", "<b>Meaning</b>"],
        ["query",            "(B, 1536)", "Current decoder LSTM hidden state"],
        ["key_j",            "(B, 1024)", "Pre-computed linear transform of encoder position j"],
        ["location_j",       "(B, 32)",   "Conv1D over cumulative attention history at position j"],
        ["energy_j",         "(B, L)",    "Unnormalised score for each encoder position"],
        ["attention_weights","(B, L)",    "Probability distribution — sums to 1.0 via softmax"],
        ["context",          "(B, 1024)", "Weighted encoder summary — what the decoder reads"],
    ]
    attn_rows = [[Paragraph(c, Body) for c in row] for row in attn_detail]
    attn_tbl = Table(attn_rows, colWidths=[3.5*cm, 2.5*cm, 8.8*cm])
    attn_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",       (0,0),(-1,-1), "TOP"),
    ]))
    story += [attn_tbl, sp(2)]

    story += [
        Paragraph("2.7  Decoder", H1),
        Paragraph(
            "The decoder generates the mel-spectrogram one frame at a time "
            "(<b>autoregressive</b> generation). At each step it uses its own previous output "
            "as input — this is why it can produce audio of any length.", Body),
    ]
    dec_steps = [
        ["<b>Step</b>", "<b>Operation</b>", "<b>Activation</b>", "<b>Output dim</b>"],
        ["1","Take previous mel frame as input (or <GO> frame at t=0)","—","(B, 80)"],
        ["2","PreNet: 3 × Linear(512) + Dropout(0.5)","ReLU","(B, 512)"],
        ["3","Concatenate prenet output + context vector","—","(B, 2048)"],
        ["4","LSTMCell layer 1 (hidden=1536)","sigmoid+tanh","(B, 1536)"],
        ["5","Compute new attention (query = layer 1 output)","softmax","(B, 1024) context"],
        ["6","LSTMCell layer 2 (hidden=1536)","sigmoid+tanh","(B, 1536)"],
        ["7","LSTMCell layer 3 (hidden=1536)","sigmoid+tanh","(B, 1536)"],
        ["8","Concatenate LSTM-3 output + context","—","(B, 2560)"],
        ["9","Mel projection Linear(2560→80)","ReLU","(B, 80) one frame"],
        ["10","Gate projection Linear(2560→1)","sigmoid","(B,) stop probability"],
    ]
    dec_rows = [[Paragraph(c, Body) for c in row] for row in dec_steps]
    dec_tbl = Table(dec_rows, colWidths=[0.8*cm, 6.5*cm, 2.8*cm, 4.7*cm])
    dec_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",       (0,0),(-1,-1), "TOP"),
    ]))
    story += [dec_tbl, sp(), PageBreak()]

    # ── SECTION 3: FORWARD PROPAGATION ───────────────────────────────────────
    story += [
        Banner("SECTION 3 — FORWARD PROPAGATION", bg=GREEN),
        sp(), hr(),
        Paragraph("3.1  What is Forward Propagation?", H1),
        Paragraph(
            "Forward propagation is the process of passing input data through every layer of "
            "the network from left (input) to right (output), computing the predicted mel "
            "spectrogram. No weights are changed during a forward pass — it is pure computation.", Body),
        Paragraph("3.2  Step-by-Step Forward Pass", H1),
    ]

    fwd_steps = [
        ("1. Text preprocessing",
         "Raw Yoruba text → NFC normalisation → digraph tokenisation → integer sequence "
         "(e.g. 'gbọ' → [token_gb, token_ọ]) → add BOS/EOS markers"),
        ("2. Tone & emotion extraction",
         "Each token gets a tone label (HIGH=0, MID=1, LOW=2) from its Unicode combining "
         "accent. Emotion tag (e.g. <happy>) is extracted and looked up in the emotion table."),
        ("3. Embedding lookup",
         "char_idx → 768-dim vectors via embedding table W_char. "
         "tone_idx → 128-dim vectors via W_tone. "
         "Concatenated → 896-dim → Linear + ReLU → 768-dim."),
        ("4. Convolutional stack",
         "5 layers of Conv1D(768, kernel=5) + BatchNorm + ReLU. Each convolution "
         "sees 5 consecutive characters simultaneously (receptive field grows with depth)."),
        ("5. Bidirectional LSTM",
         "Forward cell reads t=0..L-1; backward cell reads t=L-1..0. "
         "At each step: gates = sigmoid(linear([x_t, h_{t-1}])). "
         "Forward and backward hidden states concatenated → 1024-dim encoder output."),
        ("6. Decoder loop (teacher-forced during training)",
         "At step t, decoder receives: prenet(mel_{t-1}) + context. "
         "Three LSTM layers update their hidden states. "
         "Attention re-computes context from encoder output. "
         "mel_t = ReLU(Linear([h3, context])). "
         "gate_t = sigmoid(Linear([h3, context]))."),
        ("7. PostNet residual",
         "7 Conv1D layers with tanh activations process the full mel sequence "
         "and output a residual correction. mel_postnet = mel_decoder + residual."),
        ("8. Output",
         "mel_postnet (B, 80, T) is the final prediction. "
         "At inference, Griffin-Lim converts it to a WAV waveform."),
    ]
    for title, body in fwd_steps:
        story += [
            Paragraph(title, H3),
            Paragraph(body, Body),
        ]

    story += [sp(), InfoBox([
        "<b>Key insight:</b>  During training the decoder receives the <i>ground-truth</i> "
        "previous mel frame as input at each step (teacher forcing). This speeds up learning "
        "because the decoder always gets correct inputs rather than its own (potentially wrong) "
        "predictions. During inference (synthesis), it uses its own output from the previous step."
    ]), sp(2), PageBreak()]

    # ── SECTION 4: BACKPROPAGATION ───────────────────────────────────────────
    story += [
        Banner("SECTION 4 — BACKPROPAGATION & GRADIENT DESCENT", bg=RED),
        sp(), hr(),
        Paragraph("4.1  What is Backpropagation?", H1),
        Paragraph(
            "Backpropagation is the algorithm that adjusts the model's weights so that the "
            "predicted mel spectrogram moves closer to the ground truth. It works by computing "
            "the <b>gradient</b> of the loss function with respect to every weight using the "
            "<b>chain rule of calculus</b>.", Body),
        Paragraph(
            "Think of it this way: the loss tells us 'how wrong' the prediction is. "
            "The gradient tells each weight 'in which direction should I change to reduce the loss'. "
            "The optimiser (Adam) then takes a small step in that direction.", Body),
        sp(),
        Paragraph("4.2  The Chain Rule", H1),
        Paragraph(
            "If a network has layers A → B → C and a loss L, then the gradient of L with "
            "respect to A's weights is:", Body),
        Paragraph("∂L/∂W_A  =  ∂L/∂C  ×  ∂C/∂B  ×  ∂B/∂A  ×  ∂A/∂W_A", Code),
        Paragraph(
            "Each term is computed by the .backward() method of each layer. "
            "Gradients flow from right to left — from the loss back through PostNet, "
            "Decoder, Attention, Encoder, to the embedding table.", Body),
        sp(),
        Paragraph("4.3  Gradient Through Each Layer", H1),
    ]

    grad_data = [
        ["<b>Layer</b>", "<b>Forward</b>", "<b>Backward (gradient)</b>"],
        ["Linear",     "y = x @ W + b",
         "dW = x^T @ dy    db = sum(dy)    dx = dy @ W^T"],
        ["ReLU",       "y = max(0, x)",
         "dx = dy * (x > 0)   — zero gradient where x was negative"],
        ["Sigmoid",    "y = 1/(1+e^-x)",
         "dx = dy * y * (1 - y)   — peaks at y=0.5"],
        ["Tanh",       "y = tanh(x)",
         "dx = dy * (1 - y^2)   — peaks at y=0"],
        ["Conv1D",     "y = conv(x, W)",
         "dW = conv(x, dy)    dx = conv_full(dy, flip(W))"],
        ["LSTMCell",   "h,c = lstm(x,h,c)",
         "Backprop through 4 gates (sigmoid/tanh chain rule) at each time step"],
        ["BatchNorm",  "y = gamma*(x-mu)/sigma + beta",
         "dgamma, dbeta from chain rule; dx involves mean/variance gradients"],
        ["Softmax",    "y = softmax(e)",
         "dy * (diag(y) - y y^T)   — Jacobian-vector product"],
    ]
    grad_rows = [[Paragraph(c, Body) for c in row] for row in grad_data]
    grad_tbl = Table(grad_rows, colWidths=[2.4*cm, 5.5*cm, 6.9*cm])
    grad_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",       (0,0),(-1,-1), "TOP"),
        ("FONTNAME",     (0,1),(-1,-1), "Helvetica"),
        ("FONTSIZE",     (0,1),(-1,-1), 9),
    ]))
    story += [grad_tbl, sp(2), PageBreak()]

    # ── SECTION 5: LOSS FUNCTIONS ────────────────────────────────────────────
    story += [
        Banner("SECTION 5 — LOSS FUNCTIONS", bg=ORANGE),
        sp(), hr(),
        Paragraph("5.1  Composite Loss", H1),
        Paragraph(
            "The model is trained with a composite loss that combines four terms, each targeting "
            "a different aspect of speech quality:", Body),
        Paragraph("L_total = L_mel + L_postnet + L_gate + lambda * L_attention", Code),
        sp(),
    ]

    loss_data = [
        ["<b>Term</b>", "<b>Formula</b>", "<b>Teaches the model to...</b>", "<b>Weight</b>"],
        ["L_mel",       "MSE(mel_dec, mel_gt)",
         "Match the decoder mel frames to the ground-truth spectrogram (pitch, duration, timbre)", "1.0"],
        ["L_postnet",   "MSE(mel_postnet, mel_gt)",
         "Further refine the PostNet correction towards ground truth", "1.0"],
        ["L_gate",      "BCE(gate_logit, stop_target)",
         "Predict when to stop: 1.0 at the last mel frame, 0.0 everywhere else", "1.0"],
        ["L_attn",      "-mean(attn * log(attn))",
         "Keep attention sharp and monotonic (entropy penalty encourages focused alignment)", "0.001"],
    ]
    loss_rows = [[Paragraph(c, Body) for c in row] for row in loss_data]
    loss_tbl = Table(loss_rows, colWidths=[2.2*cm, 4.5*cm, 6.8*cm, 1.3*cm])
    loss_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",       (0,0),(-1,-1), "TOP"),
    ]))
    story += [loss_tbl, sp(2)]

    story += [
        Paragraph("5.2  Mean Squared Error (MSE) — for mel loss", H2),
        Paragraph("MSE(pred, target) = mean( (pred - target)^2 )", Code),
        Paragraph(
            "MSE penalises large differences heavily (squared). If the predicted mel has the "
            "wrong pitch at any frequency band, MSE increases. During backprop, the gradient is "
            "simply 2*(pred - target)/N — large errors get larger corrections.", Body),
        sp(),
        Paragraph("5.3  Binary Cross-Entropy (BCE) — for stop gate", H2),
        Paragraph("BCE(logit, y) = max(logit,0) - logit*y + log(1 + e^-|logit|)", Code),
        Paragraph(
            "The gate outputs a probability (0 to 1) of being the final frame. BCE is the "
            "standard loss for binary classification. Using the numerically stable form above "
            "avoids overflow when logits are large.", Body),
        sp(2), PageBreak(),
    ]

    # ── SECTION 6: ADAM OPTIMISER ────────────────────────────────────────────
    story += [
        Banner("SECTION 6 — ADAM OPTIMISER & LEARNING RATE", bg=colors.HexColor("#0891b2")),
        sp(), hr(),
        Paragraph("6.1  Adam Optimiser", H1),
        Paragraph(
            "Adam (Adaptive Moment Estimation) is the most widely used optimiser for deep learning. "
            "It maintains a <b>running average of gradients (m)</b> and a "
            "<b>running average of squared gradients (v)</b> per weight, giving each weight its "
            "own adaptive learning rate.", Body),
        Paragraph("Adam update equations:", H3),
        Paragraph("m = beta1 * m  +  (1 - beta1) * gradient        # first moment", Code),
        Paragraph("v = beta2 * v  +  (1 - beta2) * gradient^2      # second moment", Code),
        Paragraph("m_hat = m / (1 - beta1^t)                        # bias correction", Code),
        Paragraph("v_hat = v / (1 - beta2^t)                        # bias correction", Code),
        Paragraph("weight -= lr * m_hat / (sqrt(v_hat) + epsilon)", Code),
        sp(),
    ]

    adam_params = [
        ["<b>Parameter</b>", "<b>Value used</b>", "<b>Meaning</b>"],
        ["lr (alpha)",  "0.001", "Base learning rate — how large each step is"],
        ["beta1",       "0.9",   "Decay rate for gradient moving average (momentum)"],
        ["beta2",       "0.999", "Decay rate for squared gradient average (controls per-weight scale)"],
        ["epsilon",     "1e-8",  "Numerical stability — prevents division by zero"],
        ["weight_decay","1e-6",  "L2 regularisation — penalises large weights to prevent overfitting"],
        ["clip_norm",   "1.0",   "Global gradient clipping — caps total gradient norm to avoid exploding gradients"],
    ]
    adam_rows = [[Paragraph(c, Body) for c in row] for row in adam_params]
    adam_tbl = Table(adam_rows, colWidths=[3*cm, 2.5*cm, 9.3*cm])
    adam_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",       (0,0),(-1,-1), "MIDDLE"),
    ]))
    story += [adam_tbl, sp(2)]

    story += [
        Paragraph("6.2  Cosine Learning Rate Annealing", H1),
        Paragraph(
            "The learning rate is not fixed — it follows a cosine schedule that starts at "
            "0.001 and smoothly decays to 0.00001 over 300 epochs. This allows fast learning "
            "early and fine-grained adjustment late in training:", Body),
        Paragraph("lr(epoch) = lr_min + 0.5*(lr_max - lr_min) * (1 + cos(pi * epoch / total))", Code),
        sp(),
        InfoBox([
            "<b>Why cosine decay?</b>  A constant high learning rate can cause the optimiser to "
            "overshoot the minimum and oscillate. A cosine schedule reduces the rate smoothly "
            "and provably converges — it has become the default in modern TTS training."
        ]),
        sp(2), PageBreak(),
    ]

    # ── SECTION 7: TRAINING LOOP ─────────────────────────────────────────────
    story += [
        Banner("SECTION 7 — FULL TRAINING LOOP", bg=DARK),
        sp(), hr(),
        Paragraph("7.1  One Training Epoch — Step by Step", H1),
        Paragraph(
            "Training runs for 300 epochs. Each epoch processes all 2,769 training samples "
            "in batches of 8. With batch_size=8 that is approximately 346 gradient updates "
            "per epoch, and 103,800 total updates over the full training run.", Body),
        sp(),
    ]

    epoch_steps = [
        ("Step 1 — Load batch",
         "The DataLoader randomly shuffles the dataset and picks 8 samples. "
         "For each sample: load WAV → 80-band mel, load text → int sequence, "
         "look up tone sequence and emotion ID. "
         "Pad all sequences to the same length within the batch."),
        ("Step 2 — Move to GPU",
         "All numpy arrays are converted to CuPy arrays via to_device(). "
         "From this point all matrix operations run on the NVIDIA GPU in parallel — "
         "thousands of multiply-add operations execute simultaneously on CUDA cores."),
        ("Step 3 — Zero gradients",
         "All dW and db accumulators in every layer are set to zero. "
         "Forgetting this step would cause gradients from previous batches to accumulate."),
        ("Step 4 — Forward pass",
         "Data flows through Encoder → Attention → Decoder (teacher-forced) → PostNet. "
         "Each layer stores its input (self._x) for use in the backward pass."),
        ("Step 5 — Compute loss",
         "L_total = MSE(mel_dec, mel_gt) + MSE(mel_postnet, mel_gt) "
         "+ BCE(gate, stop_target) + 0.001 * Entropy(attn). "
         "Padded frames are masked out so they do not contribute to the loss."),
        ("Step 6 — Backward pass",
         "Gradients are computed layer by layer in reverse order. "
         "Each layer's .backward(grad_out) method returns grad_x and accumulates dW, db."),
        ("Step 7 — Gradient clipping",
         "The global L2 norm of all gradients is computed. "
         "If it exceeds 1.0, all gradients are scaled down proportionally. "
         "This prevents 'exploding gradients' that can destabilise LSTM training."),
        ("Step 8 — Adam weight update",
         "For each (W, dW) pair: update moment buffers m and v, "
         "apply bias correction, compute m_hat and v_hat, "
         "then W -= lr * m_hat / (sqrt(v_hat) + 1e-8)."),
        ("Step 9 — Progress bar update",
         "The tqdm inner bar advances by 1 and shows current batch loss, mel loss, gate loss. "
         "The outer epoch bar shows epoch-average train and val loss."),
        ("Step 10 — Validation (end of epoch)",
         "The model is set to eval mode (BatchNorm uses running stats, Dropout disabled). "
         "All validation batches are forward-passed without storing gradients. "
         "Mean val loss is recorded."),
        ("Step 11 — Checkpoint",
         "If val loss improved: save checkpoint_best.npz + sidecar JSON. "
         "Every 10 epochs: save checkpoint_epochNNNN.npz. "
         "Every epoch: save checkpoint_latest.npz for crash recovery."),
    ]
    for title, body in epoch_steps:
        story += [Paragraph(title, H3), Paragraph(body, Body)]

    story += [sp(), PageBreak()]

    # ── SECTION 8: GPU TRAINING ───────────────────────────────────────────────
    story += [
        Banner("SECTION 8 — GPU TRAINING WITH CUPY", bg=colors.HexColor("#4338ca")),
        sp(), hr(),
        Paragraph("8.1  How CuPy Enables GPU Training", H1),
        Paragraph(
            "CuPy is a NumPy-compatible library that stores arrays in GPU (VRAM) memory and "
            "executes operations on CUDA cores. The TTS code detects CuPy at import time "
            "and sets xp = cupy. Every array operation (matrix multiply, addition, exp, etc.) "
            "then runs on the GPU with no other code changes.", Body),
        Paragraph("GPU vs CPU for typical TTS training batch:", H2),
        CmpTable([
            ["NumPy (CPU)  ~45 sec/batch",  "CuPy (GPU)  ~1.2 sec/batch"],
            ["Sequential operations",        "Thousands of parallel CUDA cores"],
            ["RAM (system memory)",          "VRAM (GPU memory — faster bandwidth)"],
            ["One thread per op",            "Up to 10,000+ threads per op"],
            ["300 epochs ≈ 2 weeks",         "300 epochs ≈ 8–12 hours (RTX 3080)"],
        ], "CPU (NumPy)", "GPU (CuPy)"),
        sp(2),
        Paragraph("8.2  GPU/CPU Fallback Logic", H2),
        Paragraph("The automatic device selection in layers.py:", H3),
        Paragraph(
            "try:\n    import cupy as xp   # GPU\nexcept ImportError:\n    import numpy as xp  # CPU fallback",
            Code),
        Paragraph(
            "All arrays are moved to the device with to_device(arr). Results are brought "
            "back to NumPy for saving with to_numpy(arr). This design means the same model "
            "trains on a laptop CPU or a server GPU without any code changes.", Body),
        sp(2), PageBreak(),
    ]

    # ── SECTION 9: YORUBA LANGUAGE SPECIFICS ─────────────────────────────────
    story += [
        Banner("SECTION 9 — YORUBA LANGUAGE SPECIFICS", bg=colors.HexColor("#065f46")),
        sp(), hr(),
        Paragraph("9.1  Tonal System", H1),
        Paragraph(
            "Yoruba has three phonemic tones. Two words with identical consonants and vowels "
            "but different tones have completely different meanings:", Body),
    ]
    tone_data = [
        ["<b>Tone</b>", "<b>Mark</b>", "<b>Example</b>", "<b>Meaning</b>", "<b>Index</b>"],
        ["High",  "acute accent (´)", "àgbado (a-HIGH)", "maize",    "0"],
        ["Mid",   "unmarked",         "oba",             "king",      "1"],
        ["Low",   "grave accent (`)", "obà",             "something","2"],
    ]
    tone_rows = [[Paragraph(c, Body) for c in row] for row in tone_data]
    tone_tbl = Table(tone_rows, colWidths=[2*cm, 3.5*cm, 3*cm, 4.5*cm, 1.8*cm])
    tone_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
    ]))
    story += [tone_tbl, sp(2)]

    story += [
        Paragraph(
            "The model handles tones through a <b>128-dimensional tone embedding</b> per character, "
            "concatenated to the character embedding before the convolutional stack. This gives the "
            "encoder dedicated capacity to associate tone patterns with pitch contours in the audio.", Body),
        sp(),
        Paragraph("9.2  Special Characters", H2),
    ]
    char_data = [
        ["<b>Character</b>", "<b>Description</b>", "<b>In vocab?</b>"],
        ["ọ", "Open-o (under-dot) — distinct from plain o", "Yes — explicit entry"],
        ["ẹ", "Open-e (under-dot) — distinct from plain e", "Yes — explicit entry"],
        ["ṣ", "Retroflex-s (under-dot)",                    "Yes — explicit entry"],
        ["gb","Voiced bilabial-velar stop (digraph)",        "Yes — single token"],
        ["kp","Voiceless bilabial-velar stop (digraph)",     "Yes — single token"],
        ["ń", "Nasalised n (with high tone)",                "Yes — explicit entry"],
    ]
    char_rows = [[Paragraph(c, Body) for c in row] for row in char_data]
    char_tbl = Table(char_rows, colWidths=[2*cm, 9.5*cm, 3.3*cm])
    char_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
    ]))
    story += [char_tbl, sp(2)]

    story += [
        Paragraph("9.3  Emotion Conditioning", H2),
        Paragraph(
            "The model supports five emotional styles that change the prosody of the synthesised speech. "
            "Emotion is injected as a 128-dim embedding added to the decoder's initial hidden state:", Body),
    ]
    emo_data = [
        ["<b>Tag</b>","<b>Index</b>","<b>Effect on speech</b>"],
        ["<neutral>", "0", "Baseline prosody — flat, informational"],
        ["<happy>",   "1", "Higher pitch, faster rate, brighter timbre"],
        ["<sad>",     "2", "Lower pitch, slower rate, reduced energy"],
        ["<angry>",   "3", "Louder, sharper onsets, compressed dynamics"],
        ["<question>","4", "Rising intonation at the end of phrases"],
    ]
    emo_rows = [[Paragraph(c, Body) for c in row] for row in emo_data]
    emo_tbl = Table(emo_rows, colWidths=[2.5*cm, 2*cm, 10.3*cm])
    emo_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
    ]))
    story += [emo_tbl, sp(2), PageBreak()]

    # ── SECTION 10: TESTING ───────────────────────────────────────────────────
    story += [
        Banner("SECTION 10 — TESTING & EVALUATION", bg=PINK),
        sp(), hr(),
        Paragraph("10.1  What test.py Does", H1),
        Paragraph(
            "After training, test.py loads the best checkpoint and evaluates the model on "
            "held-out validation samples that were never seen during training. It measures "
            "how well the synthesised speech matches the real recordings.", Body),
        sp(),
        Paragraph("10.2  Mel Cepstral Distortion (MCD)", H1),
        Paragraph(
            "MCD is the standard objective metric for TTS quality. It measures the "
            "distance between the synthesised and ground-truth mel-frequency cepstral "
            "coefficients (MFCCs) — the perceptually important features of speech.", Body),
        Paragraph("MCD = (10 / ln(10)) * sqrt( 2 * sum_i( (c_synth_i - c_ref_i)^2 ) )", Code),
        Paragraph("Where c_synth and c_ref are the first 13 MFCCs extracted via DCT from each mel.", Body),
        sp(),
    ]

    mcd_data = [
        ["<b>MCD range</b>", "<b>Interpretation</b>"],
        ["< 6 dB",   "Excellent — very close to natural speech (professional TTS system)"],
        ["6 – 9 dB", "Good — trained Tacotron-2 with sufficient data"],
        ["9 – 15 dB","Acceptable — model is learning but may need more training or data"],
        ["> 15 dB",  "Poor — model is early in training or has alignment problems"],
    ]
    mcd_rows = [[Paragraph(c, Body) for c in row] for row in mcd_data]
    mcd_tbl = Table(mcd_rows, colWidths=[3*cm, 11.8*cm])
    mcd_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
    ]))
    story += [mcd_tbl, sp(2)]

    story += [
        Paragraph("10.3  Attention Alignment Plot", H2),
        Paragraph(
            "test.py saves a heatmap image for each evaluated sample. The x-axis is the "
            "decoder time step (audio frames), the y-axis is the encoder character position. "
            "A good model produces a <b>clear diagonal band</b> — indicating it reads characters "
            "left to right in sync with speaking them.", Body),
        Paragraph(
            "A fuzzy or scattered attention plot means the model has not yet learned to "
            "align text with audio, and more training is needed.", Body),
        sp(),
        Paragraph("10.4  Synthesiser Inference", H2),
        Paragraph("synthesizer.py autoregressive decoding loop:", H3),
        Paragraph(
            "1. Encode text → encoder_out (1, L, 1024)\n"
            "2. Initialise decoder hidden states from emotion embedding\n"
            "3. LOOP t = 0 .. max_frames:\n"
            "     a. prenet(prev_mel_frame)\n"
            "     b. attention(decoder_hidden, encoder_out) → context\n"
            "     c. 3× LSTMCell → new hidden states\n"
            "     d. mel_t = ReLU(Linear([h3, context]))\n"
            "     e. gate_t = sigmoid(Linear([h3, context]))\n"
            "     f. IF gate_t > 0.5: STOP\n"
            "4. PostNet refinement on full mel\n"
            "5. Griffin-Lim: mel → WAV waveform",
            Code),
        sp(2), PageBreak(),
    ]

    # ── SECTION 11: FILES SUMMARY ─────────────────────────────────────────────
    story += [
        Banner("SECTION 11 — FILE REFERENCE", bg=GREY),
        sp(), hr(),
        Paragraph("11.1  Project Files", H1),
    ]
    files_data = [
        ["<b>File</b>", "<b>Purpose</b>", "<b>Key contents</b>"],
        ["yoruba_dict.py",   "Language dictionary",
         "CHAR_TO_IDX, tone map, emotion tags, digraphs, normalize_yoruba()"],
        ["audio_processor.py","Audio pipeline",
         "load_wav(), compute_mel(), mel_to_wav(), griffin_lim(), de_emphasis()"],
        ["text_processor.py","Text pipeline",
         "text_to_sequence(), get_tone_sequence(), pad_sequences()"],
        ["dataset.py",       "Data loading",
         "YorubaTTSDataset, DataLoader, collate_fn, build_dataloaders()"],
        ["layers.py",        "Neural net building blocks",
         "relu, sigmoid, softmax, Linear, Conv1D, LSTMCell, BatchNorm1D, Dropout, Adam"],
        ["model.py",         "Full TTS model",
         "Encoder, LocationAttention, Decoder, PostNet, YorubaTTS, mse_loss, bce_loss"],
        ["train.py",         "Training loop",
         "train(), forward_pass(), backward_pass(), cosine_lr(), save/load checkpoint"],
        ["synthesizer.py",   "Inference / synthesis",
         "Synthesizer class, synthesize(text, emotion), synthesize_and_save()"],
        ["test.py",          "Evaluation",
         "test(), mel_cepstral_distortion(), save_alignment_plot()"],
        ["setup_env.bat",    "Environment setup",
         "Creates Python venv, installs all requirements"],
        ["requirements.txt", "Dependencies",
         "numpy, cupy-cuda12x, scipy, librosa, soundfile, tqdm, matplotlib, pandas"],
    ]
    files_rows = [[Paragraph(c, Body) for c in row] for row in files_data]
    files_tbl = Table(files_rows, colWidths=[3.5*cm, 3.5*cm, 7.8*cm])
    files_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",       (0,0),(-1,-1), "TOP"),
    ]))
    story += [files_tbl, sp(2)]

    story += [
        Paragraph("11.2  Quick Command Reference", H1),
    ]
    cmds = [
        ("Setup environment",    "setup_env.bat"),
        ("Verify dataset loads", "python dataset.py"),
        ("Start training",       "python train.py --epochs 300 --batch_size 8"),
        ("Resume training",      "python train.py --epochs 300 --resume"),
        ("Synthesise speech",    "python synthesizer.py --text \"Ẹ káàbọ̀\" --emotion happy"),
        ("Evaluate model",       "python test.py --n_samples 10"),
        ("Check GPU is active",  "python -c \"from layers import is_using_gpu; print(is_using_gpu())\""),
    ]
    cmd_data = [["<b>Task</b>","<b>Command</b>"]] + [[Paragraph(a,Body),Paragraph(b,Code)] for a,b in cmds]
    cmd_tbl = Table(cmd_data, colWidths=[4*cm, 10.8*cm])
    cmd_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",    (0,0),(-1,0),  WHITE),
        ("GRID",         (0,0),(-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LGREY]),
        ("TOPPADDING",   (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",       (0,0),(-1,-1), "MIDDLE"),
    ]))
    story += [cmd_tbl, sp(3)]

    story += [
        HRFlowable(width="100%", thickness=1, color=BLUE, spaceBefore=12, spaceAfter=8),
        Paragraph(
            "End of Document — Yoruba TTS Training &amp; Testing Guide",
            S("Footer", fontName="Helvetica-Oblique", fontSize=9, textColor=GREY, alignment=TA_CENTER)
        ),
    ]

    return story


# ── Page template with header/footer ─────────────────────────────────────────
def on_page(canvas, doc):
    canvas.saveState()
    # Header line
    canvas.setStrokeColor(colors.HexColor("#e2e8f0"))
    canvas.setLineWidth(0.5)
    canvas.line(2*cm, A4[1]-1.5*cm, A4[0]-2*cm, A4[1]-1.5*cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(2*cm, A4[1]-1.3*cm, "Yoruba TTS — Neural Network Training & Testing Guide")
    canvas.drawRightString(A4[0]-2*cm, A4[1]-1.3*cm, f"Page {doc.page}")
    # Footer line
    canvas.line(2*cm, 1.5*cm, A4[0]-2*cm, 1.5*cm)
    canvas.drawCentredString(A4[0]/2, 1.1*cm, "Built from scratch with NumPy / CuPy — No TensorFlow / PyTorch")
    canvas.restoreState()


# ── Build PDF ─────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    OUT,
    pagesize=A4,
    leftMargin=2*cm, rightMargin=2*cm,
    topMargin=2*cm,  bottomMargin=2*cm,
    title="Yoruba TTS Training & Testing Guide",
    author="Yoruba TTS Project",
    subject="Neural Network Training, Testing and Architecture",
)

story = build_story()
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(f"PDF saved to: {OUT}")
