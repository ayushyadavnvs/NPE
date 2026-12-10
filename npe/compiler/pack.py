"""Packs a program and its parameters into the memory images of the HLS engine.

The reference interpreter works on elements and parameter dicts. The engine
works on words of P channels and four parameter memories. Their widths depend
on the parallelism knobs of the build (see npe/hls/npe_types.h):
PO, PI (dense conv output / input words per cycle), PC (depthwise
channel words per cycle), RQ and RQC (depthwise / dense conv output words
requantized per cycle).

  W  dense conv weights. One word = PO x PI blocks of P x P int8, the
     weights of one cycle. Layer with cout_w output words, cin_w input words:
     output group og = output words PO*og .. PO*og+PO-1, input group ig
     likewise with PI. Word w_base + ((og * kh + ky) * kw + kx) * cin_g + ig
     holds weight[P*(PO*og+po) + o][ky][kx][P*(PI*ig+k) + c] in byte
     ((po * PI + k) * P + o) * P + c. Words past the layer's channels are 0.
     A PAD_CONST layer has one more word after its weights: the padding
     value of each input channel in its low P bytes.
  Q  dense conv constants. One word = RQC blocks (the words requantized in
     one cycle); output group og takes QG = ceil(PO / RQC) words from
     q_base + og * QG, and block j of its word i is for output word
     PO*og + RQC*i + j (zero past PO): P int32 biases, P int32 multipliers M,
     P uint8 shifts S and, only in builds whose program uses the ADD
     epilogue, P int32 residual multipliers Mb (zero for layers without ADD).
     A layer with act LUT has its activation table after its Q words, at
     q_base + cout_g * QG: 256 little-endian int16, entry k = lut[k],
     zero-padded to whole Q words.
  WD depthwise weights. One word = one kernel tap of PC channel words:
     word w_base + cg * kh * kw + ky * kw + kx holds weight[P*(PC*cg+k) + c]
     of tap (ky, kx) in byte P * k + c.
  QD depthwise constants: one word = RQ blocks of P x (bias, M, S); channel
     group cg takes ceil(PC / RQ) words from q_base + cg * ceil(PC / RQ).

  WS   weights of streamed layers (w_stream = 1), in DRAM, not on chip. The
     engine takes them as one stream, in use order (npe/hls/npe_wstream.h):
     streamed layers in program order; per layer the output groups from
     og = cout_g - 1 down to 0, each the w_per_out words that W would hold
     for it. Their w_base is unused (0). The ring at the end of W
     (NPE_W_RING words) holds them on chip while they are used; Q stays on
     chip. Image layers (constant padding word) and fc stay resident.

  fc   a fully connected layer (1x1 conv reading int32 buffer V, raw int32
     out) uses only the low P x P bytes of W words (block po = k = 0) and
     block 0 of Q words: word w_base + ow * cin_w + iw, Q word q_base + ow.
     Output channels are padded with zero weights to a multiple of P; only
     the biases are used.

Buffers: S0, A, B, C hold words of P channels, in NB banks. V holds words of
P int32 (GAP sums, fc input). IN holds the input image, one pixel per word
with only its own channels (3 for RGB) to save memory; the engine widens a
pixel to a P-channel word with zeros, and the weights of the missing channels
are zero.

pack() returns a copy of the program whose w_base / q_base fields are word
addresses in W / Q or WD / QD (in the reference program w_base is a parameter
index). Instructions the engine cannot run yet are returned unchanged and
listed.
"""
import dataclasses

import numpy as np

from npe.compiler import isa

P = 8              # channels per word
HW_BUFS = [isa.BUF_S0, isa.BUF_A, isa.BUF_B, isa.BUF_C]   # word buffers


def is_depthwise(I):
    return I.op == isa.OP_CONV and I.groups > 1 and I.groups == I.a_c == I.o_c


def is_fc(I):
    return (I.op == isa.OP_CONV and I.a_buf == isa.BUF_V and I.a_bits == 32
            and I.raw_out == 1)


def n_results(prog):
    """int32 results a run streams out: fc logits and OUT feature maps."""
    return sum(I.o_h * I.o_w * I.o_c for I in prog if I.o_buf == isa.BUF_OUT)


def has_add(prog):
    return any(I.epi == isa.EPI_ADD for I in prog)


def views_disjoint(I, x, y):
    """Do views x, y ('a', 'b' or 'o') of instruction I share no element?
    Same storage (base and pixel stride): disjoint channel ranges. Else
    disjoint address ranges."""
    def v(k):
        base, off = getattr(I, k + "_base"), getattr(I, k + "_off")
        if k == "a":
            h, w, c = I.a_h, I.a_w, I.a_c
        else:
            h, w, c = I.o_h, I.o_w, (I.out_channels() if k == "o" else I.o_c)
        pix = getattr(I, k + "_pix") or c
        return base, pix, off, c, base + off, base + (h * w - 1) * pix + off + c
    b1, p1, o1, c1, lo1, hi1 = v(x)
    b2, p2, o2, c2, lo2, hi2 = v(y)
    if (b1, p1) == (b2, p2):
        return o1 + c1 <= o2 or o2 + c2 <= o1
    return hi1 <= lo2 or hi2 <= lo1


def supported(I):
    """What the engine executes: dense and depthwise conv on 8-bit data, max
    pool, GAP, and fc (int32 in, raw int32 out)."""
    if I.op in (isa.OP_POOL_MAX, isa.OP_GAP, isa.OP_OUT, isa.OP_UPSAMPLE, isa.OP_LOAD,
                isa.OP_STORE) or is_fc(I):
        return True
    return (I.op == isa.OP_CONV and (I.groups == 1 or is_depthwise(I))
            and I.a_bits == 8 and I.o_bits == 8 and I.w_bits == 8 and not I.raw_out)


def check(I):
    """Restrictions of the word-based hardware on a supported instruction."""
    def words(*vals):
        assert all(v % P == 0 for v in vals), f"not a multiple of {P} channels: {I}"
    if is_fc(I):
        assert I.groups == 1 and I.kh == I.kw == 1 and I.a_h == I.a_w == I.o_h == I.o_w == 1
        assert I.o_buf == isa.BUF_OUT and I.epi == isa.EPI_NONE and I.w_bits == 8
        words(I.a_c, I.a_base, I.a_off)
        assert I.a_pix in (0, I.a_c)
        return
    if I.op == isa.OP_GAP:
        assert I.a_buf in HW_BUFS and I.o_buf == isa.BUF_V and I.o_bits == 32
        words(I.a_c, I.a_pix, I.a_off, I.a_base, I.o_base, I.o_off)
        assert I.o_c == I.a_c and I.o_pix in (0, I.o_c) and I.epi == isa.EPI_NONE
        return
    if I.op == isa.OP_OUT:
        assert I.a_buf in HW_BUFS and I.o_buf == isa.BUF_OUT and I.a_bits == 8
        assert (I.o_h, I.o_w) == (I.a_h, I.a_w) and 0 < I.o_c <= I.a_c
        words(I.a_c, I.a_pix, I.a_off, I.a_base)
        assert I.o_base == 0 and I.epi == isa.EPI_NONE
        return
    if I.op in (isa.OP_LOAD, isa.OP_STORE):
        load = I.op == isa.OP_LOAD
        assert (I.a_buf == isa.BUF_D and I.o_buf in HW_BUFS) if load else \
            (I.a_buf in HW_BUFS and I.o_buf == isa.BUF_D)
        assert (I.o_h, I.o_w, I.o_c) == (I.a_h, I.a_w, I.a_c) and I.epi == isa.EPI_NONE
        words(I.a_c, I.a_pix, I.a_off, I.a_base, I.o_pix, I.o_off, I.o_base)
        return
    if I.op == isa.OP_UPSAMPLE:
        assert I.a_buf in HW_BUFS and I.o_buf in HW_BUFS and I.a_bits == 8 and I.o_c == I.a_c
        assert (I.sh, I.sw, I.kh, I.kw) == (2, 2, 1, 1), "upsample: 2 x 2 nearest only"
        assert (I.o_h, I.o_w) == (2 * I.a_h, 2 * I.a_w) and I.epi == isa.EPI_NONE
        assert I.a_buf != I.o_buf or views_disjoint(I, "a", "o")
        words(I.a_c, I.a_pix, I.a_off, I.a_base, I.o_pix, I.o_off, I.o_base)
        return
    if I.op == isa.OP_POOL_MAX:
        assert I.a_buf in HW_BUFS and I.o_buf in HW_BUFS
        assert I.a_buf != I.o_buf or views_disjoint(I, "a", "o"), "pool output overlaps its input"
        assert I.a_bits == 8 and I.o_c == I.a_c and I.epi == isa.EPI_NONE
        assert max(I.pad_t, I.pad_b) < I.kh and max(I.pad_l, I.pad_r) < I.kw, \
            "a window that is all padding has no maximum"
        words(I.a_c, I.a_pix, I.a_off, I.a_base, I.o_pix, I.o_off, I.o_base)
        return
    if I.a_buf == isa.BUF_IN:
        # a row strip of the image (tiling) starts at a whole pixel
        assert I.a_c <= P and I.a_pix in (0, I.a_c) and I.a_off == 0 and I.a_base % I.a_c == 0
    else:
        assert I.a_buf in HW_BUFS
        words(I.a_c, I.a_pix, I.a_off, I.a_base)
    words(I.o_c, I.o_pix, I.o_off, I.o_base)
    assert I.act in (isa.ACT_NONE, isa.ACT_RELU, isa.ACT_RELU6, isa.ACT_LUT)
    if I.act == isa.ACT_LUT:
        assert not is_depthwise(I) and I.epi != isa.EPI_INTERLEAVE, \
            "activation table: dense conv (plain or ADD) only"
    if I.act == isa.ACT_RELU6:
        assert 0 < I.act_max < 1 << I.o_bits
    assert I.o_buf in HW_BUFS
    if is_depthwise(I):
        assert I.a_buf != isa.BUF_IN, "depthwise on the image is not supported"
        assert I.pad_mode == isa.PAD_ZERO and I.epi == isa.EPI_NONE
    if I.pad_mode == isa.PAD_CONST:
        assert I.a_c <= P, "constant padding only on a one-word input (the image)"
    if I.epi in (isa.EPI_INTERLEAVE, isa.EPI_ADD):
        words(I.b_pix, I.b_off, I.b_base)
        assert I.b_buf in HW_BUFS
        assert I.b_buf != I.a_buf, "A and B operands must be in different buffers"
    if I.epi == isa.EPI_ADD:
        assert not is_depthwise(I), "ADD is an epilogue of the dense conv unit"
        if I.b_buf == I.o_buf:   # in place: only over exactly the B view
            assert (I.b_base + I.b_off, I.b_pix or I.o_c) == \
                (I.o_base + I.o_off, I.o_pix or I.o_c) or views_disjoint(I, "b", "o"), \
                "ADD output overlaps B elsewhere"
        assert I.o_buf != I.a_buf or views_disjoint(I, "a", "o"), \
            "a conv cannot overwrite its own input"
    elif I.epi != isa.EPI_INTERLEAVE:
        assert I.epi == isa.EPI_NONE
        assert I.o_buf != I.a_buf or views_disjoint(I, "a", "o"), \
            "a conv cannot overwrite its own input"


def cdiv(a, b):
    return -(-a // b)


def streamable(I):
    """Dense conv layers whose weights can come from DRAM."""
    return (supported(I) and I.op == isa.OP_CONV and I.groups == 1 and not is_fc(I)
            and I.a_buf != isa.BUF_IN and I.pad_mode == isa.PAD_ZERO)


def pack(prog, params, peak, po=1, pi=1, pc=1, rq=None, rqc=None, ppb=4, stream=(), ring=None):
    """Returns (hw_prog, mems, cfg, skipped).
    mems: {"W", "WD", "Q", "QD", "WS": uint8 [words, bytes per word]},
    cfg: {macro name: value}. stream: indices of the layers whose weights
    stream from DRAM (see streamable); ring: W ring words (default: the
    smallest power of two that holds two groups of the largest streamed
    layer, so one group can arrive while the other is used)."""
    rq, rqc = rq or pc, rqc or po
    assert 1 <= rq <= pc and 1 <= rqc <= po and ppb & (ppb - 1) == 0
    in_c = {I.a_c for I in prog if I.a_buf == isa.BUF_IN and supported(I)}
    assert len(in_c) <= 1, "every layer reading the image must use all its channels"
    in_c = in_c.pop() if in_c else 1
    ppw = max(min(P // in_c, ppb), 1)          # image pixels packed per word
    nb = 2
    while nb < max(2 * po, pi, pc):
        nb *= 2
    add = has_add(prog)
    ql = 13 * P if add else 9 * P             # bytes of one Q block
    mem = {k: [] for k in ("W", "WD", "Q", "QD", "WS")}
    group_max = 0   # largest streamed group, words
    done = {}       # parameter index -> its packed instruction (resident weights)
    qdone = {}      # parameter index -> q_base (streamed weights)
    hw, skipped = [], []
    for n, I in enumerate(prog):
        if not supported(I):
            hw.append(I)
            skipped.append(n)
            continue
        check(I)
        if I.op in (isa.OP_POOL_MAX, isa.OP_GAP, isa.OP_OUT, isa.OP_UPSAMPLE, isa.OP_LOAD,
                    isa.OP_STORE):  # no parameters
            hw.append(I)
            continue
        p = params[I.w_base]
        if I.w_base in done and n not in stream:   # strips of one tiled layer share it
            J = done[I.w_base]
            hw.append(dataclasses.replace(I, w_base=J.w_base, q_base=J.q_base))
            continue
        if is_fc(I):
            hw.append(pack_fc(I, p, mem, add, po, pi, rqc))
        elif is_depthwise(I):
            assert I.kh * I.kw * rq >= pc, \
                f"depthwise {I.kh}x{I.kw} cannot requantize {pc} words in time at RQ={rq}"
            hw.append(pack_depthwise(I, p, mem, pc, rq))
        elif n in stream:
            assert streamable(I), f"layer {n} cannot stream its weights"
            again = I.w_base in qdone      # another strip of a tiled layer: same Q words
            tmp = {"W": [], "Q": [] if again else mem["Q"]}
            J = pack_conv(I, p, tmp, add, po, pi, ppw, rqc)
            if again:
                J = dataclasses.replace(J, q_base=qdone[I.w_base])
            qdone[I.w_base] = J.q_base
            per = I.kh * I.kw * cdiv(cdiv(I.a_c, P), pi)
            groups = [tmp["W"][g * per:(g + 1) * per] for g in range(cdiv(I.o_c // P, po))]
            for g in reversed(groups):          # the engine walks og downwards
                mem["WS"] += g
            group_max = max(group_max, per)
            hw.append(dataclasses.replace(J, w_base=0, w_stream=1))
        else:
            hw.append(pack_conv(I, p, mem, add, po, pi, ppw, rqc))
        if n not in stream:
            done[I.w_base] = hw[-1]

    # Tensor bases in the engine's program are word addresses (the reference
    # program's are element addresses): 16-bit fields then reach 512 KB. A
    # D (DRAM) view's word address is split: d_page * 65536 + base. On the
    # image (IN) the base is a pixel address, split the same way.
    for n, I in enumerate(hw):
        if n not in skipped:
            from_in = I.a_buf == isa.BUF_IN
            assert all(b % P == 0 for b in ((0 if from_in else I.a_base), I.b_base, I.o_base)), I
            a, b, o = I.a_base // P, I.b_base // P, I.o_base // P
            page = 0
            if from_in:     # the image: a pixel address, high half in d_page
                px = I.a_base // I.a_c
                page, a = px >> 16, px & 0xFFFF
            if I.a_buf == isa.BUF_D:
                page, a = a >> 16, a & 0xFFFF
            if I.o_buf == isa.BUF_D:
                page, o = o >> 16, o & 0xFFFF
            hw[n] = dataclasses.replace(I, a_base=a, b_base=b, o_base=o, d_page=page)

    def buf_words(elems):   # NB banks, plus NB words of slack for vector reads
        return cdiv(cdiv(elems, P) + nb, nb) * nb

    cfg = {"NPE_P": P, "NPE_PO": po, "NPE_PI": pi, "NPE_PC": pc, "NPE_RQ": rq, "NPE_RQC": rqc, "NPE_NB": nb,
           "NPE_LOG2NB": nb.bit_length() - 1, "NPE_HAS_ADD": int(add),
           "NPE_HAS_OUT": int(any(I.op == isa.OP_OUT for I in prog)),
           "NPE_HAS_LUT": int(any(I.act == isa.ACT_LUT for I in prog)),
           "NPE_HAS_UP": int(any(I.op == isa.OP_UPSAMPLE for I in prog)),
           "NPE_HAS_DMA": int(any(I.op in (isa.OP_LOAD, isa.OP_STORE) for I in prog)),
           "NPE_FM_WORDS": max(cdiv(peak.get(isa.BUF_D, 0), P), 1)}
    if ring is None:
        ring = 1
        while ring < 2 * group_max:
            ring *= 2
    if not group_max:
        ring = 0
    assert ring == 0 or (ring & (ring - 1) == 0 and ring >= group_max), \
        f"ring of {ring} words: needs a power of two >= {group_max} (one group)"
    for k in mem:
        cfg[f"NPE_{k}_WORDS"] = max(len(mem[k]), 1)
    cfg["NPE_W_RING"], cfg["NPE_W_RING_BASE"], cfg["NPE_WS_BITS"] = ring, len(mem["W"]), 128
    cfg["NPE_W_WORDS"] = max(len(mem["W"]) + ring, 1)
    for b in HW_BUFS:
        cfg[f"NPE_BUF_{isa.BUF_NAMES[b]}_WORDS"] = buf_words(peak.get(b, 0))
    cfg["NPE_PROG_WORDS"] = max(len(prog), 1)
    cfg["NPE_OUT_MAX"] = max(n_results(prog), 1)
    cfg["NPE_V_WORDS"] = max((peak.get(isa.BUF_V, 0) + P - 1) // P, 1)
    cfg["NPE_IN_C"] = in_c
    cfg["NPE_IN_PPB"], cfg["NPE_LOG2_IN_PPB"], cfg["NPE_IN_PPW"] = ppb, ppb.bit_length() - 1, ppw
    beat = 32
    while beat < 8 * in_c * ppb:
        beat *= 2
    cfg["NPE_IN_BEAT_BITS"] = beat             # image AXI-Stream width
    cfg["NPE_IN_PIXELS"] = max(peak.get(isa.BUF_IN, 0) // cfg["NPE_IN_C"], 1)
    width = {"W": P * P * po * pi, "WD": P * pc, "Q": ql * rqc, "QD": 9 * P * rq, "WS": P * P * po * pi}
    mems = {k: np.frombuffer(b"".join(mem[k]), np.uint8).reshape(-1, width[k]) for k in mem}
    return hw, mems, cfg, skipped


def quant_block(p, chans, add):
    """Bytes of one quant block: bias, M, S (and Mb if add) of the output
    channels `chans` (P indices; an index past the layer gives zeros)."""
    def get(k, dtype, default=0):
        v = np.asarray(p[k] if k in p else np.zeros(1)).astype(np.int64)
        out = np.full(P, default, np.int64)
        real = [i for i, c in enumerate(chans) if c < len(v)] if k in p else []
        out[real] = v[[chans[i] for i in real]]
        return out.astype(dtype).tobytes()
    return (get("bias", "<i4") + get("M", "<i4") + get("S", np.uint8, 1)
            + (get("Mb", "<i4") if add else b""))


def check_quant(p):
    M, S, bias = (np.asarray(p[k]).astype(np.int64) for k in ("M", "S", "bias"))
    assert M.min() >= 0 and M.max() < 2 ** 31 and S.min() >= 1 and S.max() <= 63
    assert np.abs(bias).max() < 2 ** 31
    if "Mb" in p:
        assert np.abs(np.asarray(p["Mb"]).astype(np.int64)).max() < 2 ** 31


def pack_conv(I, p, mem, add, po, pi, ppw=1, rqc=None):
    """An image layer (reading IN) packs ppw pixels of a kernel row into one
    input word: lane s * a_c + c holds channel c of kernel column
    kx * ppw + s, so a kernel row takes kw_c = ceil(kw / ppw) words."""
    check_quant(p)
    cin_w = cdiv(I.a_c, P)
    cout_w = I.o_c // P
    cin_g, cout_g = cdiv(cin_w, pi), cdiv(cout_w, po)
    wt = np.asarray(p["w"]).reshape(I.o_c, I.a_c, I.kh, I.kw).transpose(0, 2, 3, 1)  # [o][ky][kx][c]
    if I.a_buf == isa.BUF_IN:
        kw_c = cdiv(I.kw, ppw)
        w = np.zeros((cout_g * po * P, I.kh, kw_c, cin_g * pi * P), np.int64)
        for kx in range(I.kw):
            s = kx % ppw
            w[:I.o_c, :, kx // ppw, s * I.a_c:(s + 1) * I.a_c] = wt[:, :, kx, :]
    else:
        kw_c = I.kw
        w = np.zeros((cout_g * po * P, I.kh, I.kw, cin_g * pi * P), np.int64)  # [cout][ky][kx][cin]
        w[:I.o_c, :, :, :I.a_c] = wt
    assert w.min() >= -128 and w.max() <= 127
    w_base, q_base = len(mem["W"]), len(mem["Q"])
    for og in range(cout_g):
        for ky in range(I.kh):
            for kx in range(kw_c):
                for ig in range(cin_g):
                    # [po][o][k][c] -> byte ((po * PI + k) * P + o) * P + c
                    blk = w[og * po * P:(og + 1) * po * P, ky, kx, ig * pi * P:(ig + 1) * pi * P]
                    blk = blk.reshape(po, P, pi, P).transpose(0, 2, 1, 3)
                    mem["W"].append(blk.astype(np.int8).tobytes())
        rqc = rqc or po   # Q word = RQC blocks, the requant of one cycle
        for j0 in range(0, po, rqc):
            mem["Q"].append(b"".join(quant_block(p, range(P * (po * og + j), P * (po * og + j + 1)), add)
                                     if j < po else quant_block({}, [], add)
                                     for j in range(j0, j0 + rqc)))
    if I.act == isa.ACT_LUT:   # activation table: 256 int16 after the Q words
        qw = len(mem["Q"][-1])
        v = np.asarray(p["lut"], np.int64)
        assert v.shape == (256,) and v.min() >= -2 ** 15 and v.max() < 2 ** 15
        lut = v.astype("<i2").tobytes()
        lut += bytes(-len(lut) % qw)
        mem["Q"] += [lut[k:k + qw] for k in range(0, len(lut), qw)]
    if I.pad_mode == isa.PAD_CONST:
        pad = np.zeros(P * P * po * pi, np.uint8)
        pad[:I.a_c] = np.broadcast_to(np.asarray(p["pad"]), I.a_c) & 0xFF
        mem["W"].append(pad.tobytes())
    assert len(mem["W"]) <= 1 << 16 and q_base < 1 << 16
    return dataclasses.replace(I, w_base=w_base, q_base=q_base)


def pack_fc(I, p, mem, add, po, pi, rqc=None):
    cout_p = cdiv(I.o_c, P) * P                            # padded to words
    w = np.zeros((cout_p, I.a_c), np.int64)
    w[:I.o_c] = np.asarray(p["w"]).reshape(I.o_c, I.a_c)
    assert w.min() >= -128 and w.max() <= 127
    assert np.abs(np.asarray(p["bias"]).astype(np.int64)).max() < 2 ** 31
    w_base, q_base = len(mem["W"]), len(mem["Q"])
    wbytes, qbytes = P * P * po * pi, (13 if add else 9) * P * (rqc or po)
    for ob in range(cout_p // P):
        for iw in range(I.a_c // P):
            blk = w[P * ob:P * ob + P, P * iw:P * iw + P].astype(np.int8).tobytes()
            mem["W"].append(blk + bytes(wbytes - P * P))
        q = quant_block(dict(bias=np.asarray(p["bias"])), range(P * ob, P * ob + P), add)
        mem["Q"].append(q + bytes(qbytes - len(q)))
    assert len(mem["W"]) <= 1 << 16 and q_base < 1 << 16
    return dataclasses.replace(I, w_base=w_base, q_base=q_base)


def pack_depthwise(I, p, mem, pc, rq=None):
    check_quant(p)
    ch_g = cdiv(I.o_c // P, pc)
    w = np.zeros((ch_g * pc * P, I.kh, I.kw), np.int64)   # one kernel per channel
    w[:I.o_c] = np.asarray(p["w"]).reshape(I.o_c, I.kh, I.kw)
    assert w.min() >= -128 and w.max() <= 127
    w_base, q_base = len(mem["WD"]), len(mem["QD"])
    for cg in range(ch_g):
        ch = slice(cg * pc * P, (cg + 1) * pc * P)
        for ky in range(I.kh):
            for kx in range(I.kw):
                mem["WD"].append(w[ch, ky, kx].astype(np.int8).tobytes())
        rq = rq or pc     # QD word = RQ blocks, the requant of one cycle
        for j0 in range(0, pc, rq):
            mem["QD"].append(b"".join(quant_block(p, range(P * (pc * cg + j), P * (pc * cg + j + 1)), False)
                                      if j < pc else quant_block({}, [], False)
                                      for j in range(j0, j0 + rq)))
    assert len(mem["WD"]) <= 1 << 16 and q_base < 1 << 16
    return dataclasses.replace(I, w_base=w_base, q_base=q_base)


def config_header(cfg):
    lines = ["// Generated by npe/compiler/pack.py. Do not edit.",
             "#ifndef NPE_CONFIG_H_", "#define NPE_CONFIG_H_", ""]
    lines += [f"#define {k} {v}" for k, v in cfg.items()]
    lines += ["", "#endif // NPE_CONFIG_H_", ""]
    return "\n".join(lines)
