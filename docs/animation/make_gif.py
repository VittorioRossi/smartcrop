"""SmartCrop README animation from a real example.

GSM8K test #1, LLaDA-8B-Instruct, one token per step, 1024-token canvas.
Real: the response text (identical for both decoders on this problem), p(EOS) at t=1 for every
position, the crop at q = 0.90, and the wall-clock times of the two runs (batch size 1, H100 NVL).
Approximate: the order in which positions are filled. SmartCrop's order comes from a traced
64-step run on the same prompt (8 snapshots); the full-canvas order follows the right-to-left
pattern seen in the traced low-confidence run.

Usage: python make_gif.py example.json FRAME_DIR, then encode with ffmpeg (palettegen/paletteuse, 20 fps).
"""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EX = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

SS, W, FPS = 2, 860, 20
BG = (255, 255, 255)
INK = (28, 31, 36)
MUTED = (120, 127, 138)
FAINT = (170, 176, 185)
MASK = (230, 233, 238)
EOSF = (196, 201, 209)      # filled EOS cell
NEW = (52, 104, 222)
NEWBG = (222, 232, 252)
CROP = (232, 120, 40)
MONO = "/System/Library/Fonts/SFNSMono.ttf"
SANS = "/System/Library/Fonts/SFNS.ttf"
def F(size, mono=True):
    return ImageFont.truetype(MONO if mono else SANS, size * SS)

TOKS = EX["tokens"]
N_TXT = len(TOKS)
N = 1024
P = EX["p_eos"]
Q = 0.90
CROP_AT = next(i for i, p in enumerate(P) if p >= Q) + 1
SC_SEC, FX_SEC = EX["sc_elapsed"], EX["lc_elapsed"]

tfont, pfont = F(12), F(8)
X0, X1 = 36, W - 36
LINE = 21
CELL, CGAP = 7, 2

def layout(y0):
    """Text positions flow as chips; EOS positions are small cells after the text."""
    pos, x, y = [], X0, y0
    for tok in TOKS:
        parts = tok.split("\n")
        for j, part in enumerate(parts):
            if j > 0:
                x, y = X0, y + LINE
        label = parts[-1] if parts[-1] else (parts[0] if parts[0] else " ")
        w = max(tfont.getlength(label) / SS, 5)
        if x + w > X1:
            x, y = X0, y + LINE
        if x == X0 and label.startswith(" "):
            label = label.lstrip() or " "
            w = max(tfont.getlength(label) / SS, 5)
        pos.append(("t", x, y, w, label))
        x += w
    y += LINE + 6
    per_row = int((X1 - X0 + CGAP) // (CELL + CGAP))
    for k in range(N - N_TXT):
        r, c = divmod(k, per_row)
        pos.append(("c", X0 + c * (CELL + CGAP), y + r * (CELL + CGAP), CELL, None))
    rows = math.ceil((N - N_TXT) / per_row)
    return pos, y + rows * (CELL + CGAP)

TOP_Y = 112
POS_TOP, top_end = layout(TOP_Y)
BOT_LABEL = int(top_end + 22)
POS_BOT, bot_end = layout(BOT_LABEL + 28)
H = int(bot_end + 28)

# ---- fill orders
rng = np.random.default_rng(1)
bucket = EX["sc_bucket"]
ORDER_SC = sorted(range(CROP_AT), key=lambda i: (bucket[i], -i + rng.normal(0, 3)))
def fixed_key(i):
    if i < 5:                       # the opening words settle early in the trace
        return -900 + rng.normal(0, 40)
    return -i + rng.normal(0, 6)
ORDER_FX = sorted(range(N), key=fixed_key)

# ---- timeline
T_MASK, T_P, T_CROP, T_HOLD = 1.0, 2.2, 1.4, 3.4
t_p = T_MASK
t_crop = t_p + T_P
t_gen = t_crop + T_CROP
REAL_PER_ANIM = SC_SEC / 3.0          # SmartCrop's real run plays in 3 s
FF = 12.0                             # fast-forward for the rest of the full-canvas run
t_sc_end = t_gen + SC_SEC / REAL_PER_ANIM
t_fx_end = t_sc_end + (FX_SEC - SC_SEC) / (REAL_PER_ANIM * FF)
TOTAL = t_fx_end + T_HOLD

def real_clock(t):
    if t < t_gen:
        return 0.0
    if t <= t_sc_end:
        return (t - t_gen) * REAL_PER_ANIM
    return min(SC_SEC + (t - t_sc_end) * REAL_PER_ANIM * FF, FX_SEC)

def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)

def mix(a, b, u):
    return tuple(int(round(a[k] + (b[k] - a[k]) * u)) for k in range(3))

def heat(p):
    return mix(MASK, CROP, min(1.0, p) ** 1.5)

def draw(d, pos, filled, keep, show_p, crop_u):
    s = lambda v: v * SS
    for i, (kind, x, y, w, label) in enumerate(pos):
        gone = i >= keep
        if gone and crop_u >= 1:
            continue
        if kind == "t":
            box = (s(x + 0.5), s(y + 2), s(x + w - 0.5), s(y + 18))
            if i in filled:
                age = filled[i]
                if age < 0.3:
                    d.rectangle(box, fill=mix(NEWBG, BG, ease(age / 0.3)))
                d.text((s(x), s(y + 10)), label, font=tfont, fill=mix(NEW, INK, ease(age / 0.5)), anchor="lm")
            else:
                col = mix(MASK, heat(P[i]), show_p)
                if gone:
                    col = mix(col, BG, crop_u)
                d.rectangle(box, fill=col)
                if show_p > 0.05 and w >= 22 and not gone:
                    d.text((s(x + w / 2), s(y + 10)), f"{P[i]:.2f}"[1:], font=pfont,
                           fill=mix(col, INK, 0.75 * show_p), anchor="mm")
        else:
            box = (s(x), s(y), s(x + w), s(y + w))
            if i in filled:
                d.rectangle(box, fill=EOSF)
            else:
                col = mix(MASK, heat(P[i]), show_p)
                if gone:
                    col = mix(col, BG, crop_u)
                d.rectangle(box, fill=col)

def frame(t):
    img = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(img)
    s = lambda v: v * SS
    d.text((s(X0), s(14)), "GSM8K test #1  ·  LLaDA-8B-Instruct  ·  one token per step", font=F(11, False), fill=MUTED)
    d.text((s(X0), s(32)), EX["question"], font=F(14, False), fill=INK)

    clock = real_clock(t)
    # ---- SmartCrop panel
    d.text((s(X0), s(TOP_Y - 30)), "SmartCrop", font=F(14, False), fill=NEW)
    if t < t_p:
        st, col = "1024 masked positions", MUTED
    elif t < t_crop:
        st, col = "t = 1: p(EOS) at every position", CROP
    elif t < t_gen:
        st, col = f"crop where p(EOS) ≥ {Q:.2f}: keep {CROP_AT} of 1024", CROP
    elif t < t_sc_end:
        st, col = f"{clock:4.1f} s", MUTED
    else:
        st, col = f"{SC_SEC:4.1f} s  done", NEW
    d.text((s(X1), s(TOP_Y - 29)), st, font=F(12, False), fill=col, anchor="ra")

    show_p = 0.0
    if t >= t_p:
        show_p = ease((t - t_p) / 0.6)
        if t >= t_gen:
            show_p *= 1 - ease((t - t_gen) / 0.5)
    crop_u = ease((t - t_crop) / 0.9) if t >= t_crop else 0.0
    keep = CROP_AT if t >= t_crop else N

    filled = {}
    if t >= t_gen:
        k = int(min(t - t_gen, t_sc_end - t_gen) / (t_sc_end - t_gen) * CROP_AT)
        for j in range(k):
            filled[ORDER_SC[j]] = t - (t_gen + j * (t_sc_end - t_gen) / CROP_AT)
    draw(d, POS_TOP, filled, keep, show_p, crop_u)

    # ---- full-canvas panel
    d.line((s(X0), s(BOT_LABEL - 10), s(X1), s(BOT_LABEL - 10)), fill=(236, 238, 242), width=SS)
    d.text((s(X0), s(BOT_LABEL)), "Confidence-based decoding, full 1024-token canvas", font=F(14, False), fill=INK)
    if t < t_gen:
        st, col = "1024 masked positions", MUTED
    elif clock < FX_SEC:
        ff = "   ▶▶ 12x" if t > t_sc_end else ""
        st, col = f"{clock:4.1f} s{ff}", MUTED
    else:
        st, col = f"{FX_SEC:4.1f} s  done", INK
    d.text((s(X1), s(BOT_LABEL + 1)), st, font=F(12, False), fill=col, anchor="ra")
    ffilled = {}
    if t >= t_gen:
        frac = clock / FX_SEC
        k = int(frac * N)
        for j in range(k):
            jt = j / N * FX_SEC
            at = t_gen + (jt / REAL_PER_ANIM if jt <= SC_SEC else (SC_SEC / REAL_PER_ANIM + (jt - SC_SEC) / (REAL_PER_ANIM * FF)))
            ffilled[ORDER_FX[j]] = t - at
    draw(d, POS_BOT, ffilled, N, 0.0, 0.0)

    if t >= t_fx_end:
        a = ease((t - t_fx_end) / 0.5)
        d.text((s(X1), s(H - 16)), f"SmartCrop: {FX_SEC / SC_SEC:.0f}x faster on this problem, same answer",
               font=F(12, False), fill=mix(BG, NEW, a), anchor="ra")
    d.text((s(X0), s(H - 16)), "Real model output and timings; fill order approximate.", font=F(10, False), fill=FAINT)
    return img.resize((W, H), Image.LANCZOS)

n = int(TOTAL * FPS)
for k in range(n):
    frame(k / FPS).save(os.path.join(OUT, f"f{k:04d}.png"))
print(n, "frames; crop", CROP_AT, "size", W, H, "times", round(SC_SEC, 1), round(FX_SEC, 1))
