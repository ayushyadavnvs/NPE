"""Feature-map tiling: run any layer whose tensors live in DRAM (buffer D)
strip by strip through on-chip tiles.

split(I, tiles) takes one instruction of the reference program whose A, B or
output view is in D, and returns the instructions that do the same work
with only on-chip views in the compute instructions:

  for each strip of output rows y0 .. y1:
      LOAD  the A rows that strip needs (with the halo of the window) into
            tile 'a', if A is in D;  LOAD the B rows into tile 'b', if B is
      <the instruction on the strip: its views moved to the tiles or to the
            strip's rows, top / bottom padding only on the first / last strip>
      STORE tile 'o' to the strip's rows of the output, if it is in D

It knows nothing about the model or the front end: only how each op maps
output rows to input rows (windowed ops: conv, depthwise, pool; upsample;
row-for-row ops: OUT, copies). A tile is (buffer, base, capacity in
elements); tile 'a' and tile 'b' must be in different buffers (two reads per
cycle). The strip height is the largest that fits every tile used. A view
in a tile is compact (pixel stride = its channels).

Ops that need every row at once (GAP) are not split: their D input is
loaded whole, so it must fit tile 'a'.
"""
import dataclasses

from npe.compiler import isa

D = isa.BUF_D


class TileError(ValueError):
    pass


def windowed(I):
    return I.op in (isa.OP_CONV, isa.OP_POOL_MAX) and I.a_buf not in (isa.BUF_V,)


def in_rows(I, y0, y1):
    """Input rows [r0, r1) that output rows [y0, y1) read, and the strip's
    (pad_t, pad_b)."""
    if I.op == isa.OP_UPSAMPLE:
        return y0 // I.sh, -(-y1 // I.sh), 0, 0
    if windowed(I):
        top = y0 * I.sh - I.pad_t
        bot = (y1 - 1) * I.sh - I.pad_t + I.kh
        r0, r1 = max(top, 0), min(bot, I.a_h)
        return r0, r1, r0 - top, bot - r1
    if I.op == isa.OP_GAP:
        return 0, I.a_h, 0, 0
    return y0, y1, 0, 0          # row for row (OUT, copies)


def out_rows(I):
    return 1 if I.op == isa.OP_GAP else I.o_h


def strip_height(I, tiles):
    """Largest output strip that fits every tile it needs."""
    H = out_rows(I)
    if I.op == isa.OP_GAP:
        return H
    step = I.sh if I.op == isa.OP_UPSAMPLE else 1
    best = None
    for h in range(step, H + step, step):
        h = min(h, H)
        if not fits(I, h, tiles):
            break
        best = h
    if best is None:
        raise TileError(f"no strip of {I.op} fits the tiles: {I}")
    return best


def need(I, h):
    """Elements per tile role for a strip of h output rows (the tallest
    such strip: a middle one)."""
    if windowed(I):
        rows = min((h - 1) * I.sh + I.kh, I.a_h)
    elif I.op == isa.OP_UPSAMPLE:
        rows = -(-h // I.sh)
    elif I.op == isa.OP_GAP:
        rows = I.a_h
    else:
        rows = h
    return {"a": rows * I.a_w * I.a_c, "b": h * I.o_w * I.o_c,
            "o": h * I.o_w * I.out_channels()}


def fits(I, h, tiles):
    n = need(I, h)
    return all(n[r] <= tiles[r][2] for r in roles_in_d(I))


def roles_in_d(I):
    r = []
    if I.a_buf == D:
        r.append("a")
    if I.epi in (isa.EPI_ADD, isa.EPI_INTERLEAVE) and I.b_buf == D:
        r.append("b")
    if I.o_buf == D:
        r.append("o")
    return r


def split(I, tiles):
    """Instructions for I with its D views tiled (see module doc)."""
    roles = roles_in_d(I)
    if not roles:
        return [I]
    assert I.op not in (isa.OP_LOAD, isa.OP_STORE)
    if "a" in roles and "b" in roles:
        assert tiles["a"][0] != tiles["b"][0], "tiles a and b must be in different buffers"
    if "a" in roles and I.epi in (isa.EPI_ADD, isa.EPI_INTERLEAVE) and "b" not in roles:
        assert I.b_buf != tiles["a"][0], "B is in the buffer of tile a"
    if "b" in roles and "a" not in roles:
        assert I.a_buf != tiles["b"][0], "A is in the buffer of tile b"
    H = out_rows(I)
    h = strip_height(I, tiles)
    out = []
    apix = I.a_pix or I.a_c
    opix = I.o_pix or I.out_channels()
    bpix = I.b_pix or I.o_c
    use_b = I.epi in (isa.EPI_ADD, isa.EPI_INTERLEAVE)
    for y0 in range(0, H, h):
        y1 = min(y0 + h, H)
        r0, r1, pt, pb = in_rows(I, y0, y1)
        S = dataclasses.replace(I)
        if I.op != isa.OP_GAP:
            S.o_h = y1 - y0
        S.a_h = r1 - r0
        if windowed(I):
            S.pad_t, S.pad_b = pt, pb
        # A: loaded into tile a, or the strip's rows where it is
        if "a" in roles:
            tb, tbase, _ = tiles["a"]
            out.append(isa.Instr(op=isa.OP_LOAD, a_buf=D, a_base=I.a_base + r0 * I.a_w * apix,
                                 a_h=r1 - r0, a_w=I.a_w, a_c=I.a_c, a_pix=apix, a_off=I.a_off,
                                 a_signed=I.a_signed, o_buf=tb, o_base=tbase, o_h=r1 - r0,
                                 o_w=I.a_w, o_c=I.a_c, o_pix=I.a_c, o_signed=I.a_signed))
            S.a_buf, S.a_base, S.a_pix, S.a_off = tb, tbase, I.a_c, 0
        else:
            S.a_base = I.a_base + r0 * I.a_w * apix
        if use_b:
            if "b" in roles:
                tb, tbase, _ = tiles["b"]
                out.append(isa.Instr(op=isa.OP_LOAD, a_buf=D, a_base=I.b_base + y0 * I.o_w * bpix,
                                     a_h=y1 - y0, a_w=I.o_w, a_c=I.o_c, a_pix=bpix, a_off=I.b_off,
                                     o_buf=tb, o_base=tbase, o_h=y1 - y0, o_w=I.o_w, o_c=I.o_c,
                                     o_pix=I.o_c))
                S.b_buf, S.b_base, S.b_pix, S.b_off = tb, tbase, I.o_c, 0
            else:
                S.b_base = I.b_base + y0 * I.o_w * bpix
        # output: into tile o, then stored; or the strip's rows where it is
        if "o" in roles:
            tb, tbase, _ = tiles["o"]
            S.o_buf, S.o_base, S.o_pix, S.o_off = tb, tbase, I.out_channels(), 0
            out.append(S)
            out.append(isa.Instr(op=isa.OP_STORE, a_buf=tb, a_base=tbase, a_h=y1 - y0,
                                 a_w=I.o_w, a_c=I.out_channels(), a_pix=I.out_channels(),
                                 o_buf=D, o_base=I.o_base + y0 * I.o_w * opix, o_h=y1 - y0,
                                 o_w=I.o_w, o_c=I.out_channels(), o_pix=opix, o_off=I.o_off))
        else:
            if I.o_buf not in (isa.BUF_OUT, isa.BUF_V):
                S.o_base = I.o_base + y0 * I.o_w * opix
            out.append(S)
    return out
