#ifndef NPE_DMA_H_
#define NPE_DMA_H_

#include "npe_mem.h"

// Feature DMA: LOAD copies a view of the DRAM feature memory FM (buffer D)
// into an on-chip buffer, STORE copies an on-chip view out to FM. A view is
// H x W pixels of cout_w words, with any pixel stride on either side (a
// channel range of a wider tensor, a row strip of a big one). One word per
// cycle: pixel by pixel, word by word.
//
// Only in builds whose program has LOAD / STORE (NPE_HAS_DMA). FM is an AXI
// master port of the top level; the compiler (compiler/tiling.py) uses these
// two ops to run layers on tensors that live in DRAM, strip by strip.
inline void npe_dma(const npe_dec_t &d, NPE_BUF_PARAMS) {
#pragma HLS INLINE off
  const int total = d.out_h * d.out_w * d.cout_w;
  int cw = 0;              // word within the pixel
  int src = d.a_first;     // first word of the current pixel, source view
  int dst = d.o_first;     // ... destination view

dma_loop:
  for (int i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 100000
    npe_word_t w;
    if (d.load) {
      w = FM[src + cw];
    } else {
      npe_word_t av[NPE_NB], bv[NPE_NB];
      npe_read_ab(d, S0, A, B, C, src + cw, src + cw, av, bv);
      w = av[0];
    }
    if (d.load) {
      npe_word_t v[NPE_NB];
      for (int k = 0; k < NPE_NB; k++)
        v[k] = w;
      npe_write_o(d, S0, A, B, C, true, dst + cw, 1, v);
    } else {
      FM[dst + cw] = w;
    }
    if (cw != d.cout_w - 1) {
      cw++;
    } else {
      cw = 0;
      src += d.a_step;
      dst += d.o_step;
    }
  }
}

#endif // NPE_DMA_H_
