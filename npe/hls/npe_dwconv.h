#ifndef NPE_DWCONV_H_
#define NPE_DWCONV_H_

#include "npe_mem.h"
#include "npe_wstream.h"

// The window unit: depthwise convolution, max pool and global average pool
// (GAP), which all walk a kh x kw window per channel. One unit, so the three
// share one buffer read network, one write network and one address
// generator.
//
// Depthwise: every channel is convolved with its own kh x kw kernel
// (groups = channels). Any kernel size, stride and zero padding.
// Max pool: the lane-wise maximum over the window instead of the sum of
// products; padding positions are skipped. The PC words of a group are
// written in its last tap cycle, with no requantization.
// Upsample (2x nearest): a pool with a 1x1 window, whose input pixel moves
// on only every second output column and row, so each input pixel is
// written to 2 x 2 output pixels.
// GAP: one window of a_h x a_w with weight 1, and one channel word per group
// (the decoder sets that up); the int32 sums of the word go to buffer V in
// its last tap cycle. One input word per cycle, as before.
//
// Each clock cycle reads PC consecutive channel words of one input pixel and
// multiplies them lane by lane with one kernel tap of those channels: P * PC
// multipliers. One group of PC output words needs kh * kw cycles. Loop
// order: output pixel, channel group, kernel row, kernel column. The weight
// address (WD) therefore just counts up within a pixel. Words past the
// layer's channels (a partial last group) are masked and not written.
//
// Input pixel of output pixel (oy, ox) and tap (ky, kx), and padding, are as
// in npe_conv. The input and output are in different buffers (checked by
// the packer).
//
// Requantization is shared: the sums of a finished group are copied to a
// pending register in its last tap cycle, and requantized and written RQ
// words per cycle (NPE_RQ, a knob) during the next group's taps. That needs
// kh * kw * RQ >= PC (checked by the packer); the loop runs PC / RQ extra
// cycles at the end to drain the last group.
//
// Each cycle also takes in a weight-stream beat for later streamed conv
// layers, if the ring has room (npe_wstream.h).
inline void npe_dwconv(const npe_dec_t &d, NPE_BUF_PARAMS, NPE_MEM_PARAMS) {
#pragma HLS INLINE off
  const bool is_dw = d.run_dw, is_pool = d.run_pool, is_gap = d.run_gap;
  npe_acc_t acc[NPE_PC][NPE_P]; // running sums of the current channel group
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 0
  npe_acc_t pend[NPE_PC][NPE_P]; // sums of the last finished group
#pragma HLS ARRAY_PARTITION variable = pend complete dim = 0
  // Reads and writes go to different buffers.
#pragma HLS DEPENDENCE variable = S0 inter false
#pragma HLS DEPENDENCE variable = A inter false
#pragma HLS DEPENDENCE variable = B inter false
#pragma HLS DEPENDENCE variable = C inter false
#pragma HLS DEPENDENCE variable = W inter false

  const int taps = d.kh * d.kw;
  const int steps = d.out_h * d.out_w * d.ch_g * taps;
  const int drain = (NPE_PC + NPE_RQ - 1) / NPE_RQ; // cycles to requant a group
  const int total = steps + (is_dw ? drain : 0);
  const int grp = is_gap ? 1 : NPE_PC; // words per channel group
  int ox = 0;              // output pixel column
  bool oy_odd = false;     // upsample: the output row is odd
  int cg = 0;              // channel group
  int cg_off = 0;          // its first word within the pixel: cg * grp
  int ky = 0, kx = 0;      // kernel position
  int iy0 = -d.pad_t, ix0 = -d.pad_l; // input position of tap (0, 0)
  const int a_origin = d.a_first - d.pad_t * d.a_line_step - d.pad_l * d.a_step;
  int a_row = a_origin;    // address of tap (0, 0), group 0, pixel (oy, 0)
  int a_pixel = a_origin;  // ... pixel (oy, ox)
  int a_line = a_origin;   // address of tap (ky, 0), group cg
  int a_tap = a_origin;    // address of tap (ky, kx), group cg
  int o_pixel = d.o_first; // output word address of the current pixel
  int w_addr = d.w_base;   // next WD word
  int q_addr = d.q_base;   // first QD word of the current channel group
  // Pending group: its QD word, first output word, real words, and the next
  // of its words to requantize (pend_k >= pend_n: nothing pending).
  int pend_q = d.q_base, pend_o = 0, pend_n = 0, pend_k = 0;

dwconv_loop:
  for (int i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
    npe_ws_take(WS, WR, W, WR.pos); // weights of later streamed layers
    const bool last_kx = (kx == d.kw - 1);
    const bool last_ky = (ky == d.kh - 1);
    const bool first_tap = (ky == 0 && kx == 0);
    const bool last_tap = last_ky && last_kx;
    const int iy = iy0 + ky, ix = ix0 + kx;
    const bool inside = (iy >= 0 && iy < d.a_h && ix >= 0 && ix < d.a_w);

    const bool step = (i < steps); // else: draining the last group

    // Read PC words (zero at a padding position or past the channels).
    int a_addr = inside ? a_tap : 0;
    npe_word_t av[NPE_NB], bv[NPE_NB];
    npe_read_ab(d, S0, A, B, C, a_addr, a_addr, av, bv);

    // Requantize and write RQ words of the pending group.
    npe_qdword_t quant = QD[pend_q];
    npe_word_t result[NPE_NB];
  dwconv_rq_word:
    for (int j = 0; j < NPE_NB; j++) {
      result[j] = 0;
      if (j < NPE_RQ) {
      dwconv_rq_lane:
        for (int c = 0; c < NPE_P; c++) {
          // word pend_k + j of the group; pend_k is a multiple of RQ
          // (its quant block is block j of QD word pend_q)
          npe_acc_t sum = 0;
        dwconv_rq_sel:
          for (int k = j; k < NPE_PC; k += NPE_RQ)
            if (k - j == pend_k)
              sum = pend[k][c];
          const int q = 72 * NPE_P * j;
          npe_acc_t bias = (ap_int<32>)quant.range(q + 32 * c + 31, q + 32 * c);
          ap_int<32> M = quant.range(q + 32 * NPE_P + 32 * c + 31, q + 32 * NPE_P + 32 * c);
          ap_uint<6> S = quant.range(q + 64 * NPE_P + 8 * c + 5, q + 64 * NPE_P + 8 * c);
          result[j].range(8 * c + 7, 8 * c) = npe_requant(sum + bias, M, S, d.lo, d.hi);
        }
      }
    }
    int n_wr = pend_n - pend_k;
    if (n_wr > NPE_RQ)
      n_wr = NPE_RQ;
    const int rq_addr = pend_o + pend_k; // written below, with the pool's
    if (pend_k < pend_n) {
      pend_k += NPE_RQ;
      pend_q++; // QD word of the next RQ words
    }

    // One tap of PC words: multiply-accumulate (depthwise; GAP with weight
    // 1) or maximum (pool).
    npe_dwword_t weights = WD[w_addr];
    npe_word_t pooled[NPE_NB]; // pool: the window maxima so far, as bytes
    npe_vword_t sums = 0;      // GAP: the sums of word 0
  dwconv_word:
    for (int k = 0; k < NPE_NB; k++) {
      pooled[k] = 0;
      if (k < NPE_PC) {
        bool real = inside && (cg_off + k < d.cout_w) && (!is_gap || k == 0);
        npe_word_t x = real ? av[k] : (npe_word_t)0;
      dwconv_lane:
        for (int c = 0; c < NPE_P; c++) {
          int l = NPE_P * k + c; // lane within the group
          ap_int<8> w = is_gap ? (ap_int<8>)1 : (ap_int<8>)weights.range(8 * l + 7, 8 * l);
          ap_int<9> xl = npe_lane(x, c, d.a_signed);
          npe_acc_t sum = (first_tap ? (npe_acc_t)0 : acc[k][c]) + xl * w;
          // max pool: the first tap starts the max; padding never wins
          npe_acc_t m = first_tap ? (npe_acc_t)-256 : acc[k][c];
          if (inside && xl > m)
            m = xl;
          npe_acc_t v = is_pool ? m : sum;
          acc[k][c] = v;
          pooled[k].range(8 * c + 7, 8 * c) = (ap_uint<8>)v;
          if (k == 0)
            sums.range(32 * c + 31, 32 * c) = v;
          if (step && last_tap)
            pend[k][c] = v;
        }
      }
    }
    int n_real = d.cout_w - cg_off;
    if (n_real > NPE_PC)
      n_real = NPE_PC;
    const bool group_done = step && last_tap;
    if (group_done && is_dw) { // it becomes the pending group
      pend_n = n_real;
      pend_k = 0;
      pend_q = q_addr;
      pend_o = o_pixel + cg_off;
    }
    if (group_done && is_gap)
      V[o_pixel + cg_off] = sums;

    // One write network: depthwise writes the requantized pending words,
    // pool its finished group.
    npe_word_t wv[NPE_NB];
  dwconv_wsel:
    for (int k = 0; k < NPE_NB; k++)
      wv[k] = is_pool ? pooled[k] : result[k];
    npe_write_o(d, S0, A, B, C, is_pool ? group_done : (is_dw && n_wr > 0),
                is_pool ? o_pixel + cg_off : rq_addr,
                is_pool ? n_real : n_wr, wv);
    if (!step)
      continue;

    // Advance, innermost first: kernel column, kernel row, channel group,
    // output pixel. Addresses only ever add.
    if (is_dw)
      w_addr++;
    if (!last_kx) {
      kx++;
      a_tap += d.a_step;
    } else {
      kx = 0;
      if (!last_ky) {
        ky++;
        a_line += d.a_line_step;
        a_tap = a_line;
      } else {
        ky = 0;
        if (cg != d.ch_g - 1) {
          cg++;
          cg_off += grp;
          q_addr += NPE_QDG;
        } else {
          cg = 0;
          cg_off = 0;
          q_addr = d.q_base;
          w_addr = d.w_base;
          o_pixel += d.o_step;
          if (ox != d.out_w - 1) {
            if (!d.up || (ox & 1)) { // upsample: next input pixel after an odd column
              ix0 += d.stride_w;
              a_pixel += d.a_col_step;
            }
            ox++;
          } else { // next output row
            ox = 0;
            ix0 = -d.pad_l;
            if (!d.up || oy_odd) {
              iy0 += d.stride_h;
              a_row += d.a_row_step;
            }
            oy_odd = !oy_odd;
            a_pixel = a_row;
          }
        }
        a_line = a_pixel + cg_off; // tap (0, 0) of the new group
        a_tap = a_line;
      }
    }
  }
}

#endif // NPE_DWCONV_H_
