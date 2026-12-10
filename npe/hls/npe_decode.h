#ifndef NPE_DECODE_H_
#define NPE_DECODE_H_

#include "npe_types.h"

#ifndef NPE_HAS_OUT
#define NPE_HAS_OUT 0 // no feature-map output unit unless the program has one
#endif
#ifndef NPE_HAS_LUT
#define NPE_HAS_LUT 0 // no activation tables unless the program has one
#endif
#ifndef NPE_HAS_DMA
#define NPE_HAS_DMA 0 // no DRAM feature memory unless the program has LOAD / STORE
#endif
#ifndef NPE_HAS_UP
#define NPE_HAS_UP 0 // no 2x upsample unless the program has one
#endif

// An instruction after decoding: everything the datapath needs, in the units
// the hardware works in (words of P channels instead of channels).
struct npe_dec_t {
  // what to run
  bool run_conv;     // dense convolution (groups 1)
  bool run_dw;       // depthwise convolution (groups = channels)
  bool run_pool;     // max pool
  bool run_gap;      // global average pool (sum) into V
  bool run_fc;       // fully connected: V in, int32 out to OUT
  bool run_out;      // feature map of A out to OUT (op OUT)
  bool run_dma;      // LOAD (D -> on chip) or STORE (on chip -> D)
  bool load;         // LOAD (else STORE)
  bool up;           // 2x nearest upsample: a pool with a 1x1 window whose
                     // input pixel advances every second output pixel / row
  bool lut;          // activation table (act LUT) after the requant
  bool o_signed;     // output bytes are int8 (the table's values)
  bool interleave;   // epilogue INTERLEAVE
  bool add;          // epilogue ADD (residual)
  bool use_b;        // the epilogue reads operand B
  bool b_signed;     // operand B bytes are int8 (else uint8)
  // loop bounds
  int out_h, out_w;  // output pixels
  int cin_w, cout_w; // input / output words per pixel that this layer uses
  int cin_g, cout_g; // conv: input / output word groups (of PI / PO words)
  int ch_g;          // depthwise, pool: channel word groups (of PC words)
  int out_c;         // output channels (fc, OUT: how many results per pixel go to OUT)
  int kh, kw;        // kernel size
  int kw_c;          // kernel column steps: kw, or ceil(kw / IN_PPW) on the
                     // image (IN_PPW pixels of a kernel row per word)
  int a_kstep;       // address step of one kernel column step
  // input A: word address of pixel (y, x) = a_first + (y * a_w + x) * a_step
  int a_buf, a_first, a_step, a_h, a_w;
  int stride_h, stride_w, pad_t, pad_l;
  bool pad_const;    // padding value comes from the W memory (else 0)
  bool a_signed;     // input bytes are int8 (else uint8)
  // address steps, multiplied out once here so the unit only adds
  int a_row_step;    // one output row down:   stride_h * a_w * a_step
  int a_col_step;    // one output pixel right: stride_w * a_step
  int a_line_step;   // one kernel row down:   a_w * a_step
  int w_per_out;     // weight words per output group: kh * kw_c * cin_g
  // operand B (INTERLEAVE, ADD), same pixel grid as the output
  int b_buf, b_first, b_step;
  // output
  int o_buf, o_first, o_step;
  // requant clamp range: includes the activation
  int lo, hi;
  // parameters
  int w_base, q_base;
  bool w_stream;     // weights come through the W ring (npe_wstream.h)
};

// Channel counts and offsets are multiples of P (checked by the packer), so
// dividing by P is exact. Tensor bases (a_base, b_base, o_base) are already
// word addresses in the engine's program (pack.py).
inline npe_dec_t npe_decode(const npe_instr_t &I) {
#pragma HLS INLINE
  npe_dec_t d;
  const bool conv8 = (I.op == NPE_OP_CONV && I.a_bits == 8 && !I.raw_out);
  d.run_conv = conv8 && I.groups == 1;
  d.run_dw = conv8 && I.groups > 1 && I.groups == I.a_c && I.a_c == I.o_c;
  d.run_pool = (I.op == NPE_OP_POOL_MAX);
  d.run_gap = (I.op == NPE_OP_GAP);
  d.run_fc = (I.op == NPE_OP_CONV && I.a_buf == NPE_BUF_V && I.raw_out);
  d.run_out = NPE_HAS_OUT && (I.op == NPE_OP_OUT);
  d.up = NPE_HAS_UP && (I.op == NPE_OP_UPSAMPLE);
  d.load = (I.op == NPE_OP_LOAD);
  d.run_dma = NPE_HAS_DMA && (d.load || I.op == NPE_OP_STORE);
  d.run_pool = d.run_pool || d.up;
  d.lut = NPE_HAS_LUT && (I.act == NPE_ACT_LUT);
  d.o_signed = I.o_signed;
  d.interleave = (I.epi == NPE_EPI_INTERLEAVE);
  d.add = NPE_HAS_ADD && (I.epi == NPE_EPI_ADD);
  d.use_b = d.interleave || d.add;
  d.b_signed = I.b_signed;
  d.out_h = I.o_h;
  d.out_w = I.o_w;
  // The image buffer holds one pixel per word, whatever its channel count.
  const bool from_in = (I.a_buf == NPE_BUF_IN);
  d.cin_w = from_in ? 1 : I.a_c / NPE_P;
  d.kh = I.kh;
  d.kw = I.kw;
  d.cout_w = (I.o_c + NPE_P - 1) / NPE_P; // fc, OUT: rounded up to words
  d.out_c = I.o_c;
  d.cin_g = (d.cin_w + NPE_PI - 1) / NPE_PI;
  d.cout_g = (d.cout_w + NPE_PO - 1) / NPE_PO;
  d.ch_g = (d.cout_w + NPE_PC - 1) / NPE_PC;

  // A pixel stride of 0 in the instruction means "the tensor's own channels".
  int a_pix = I.a_pix ? I.a_pix : I.a_c;
  int out_c = d.interleave ? 2 * I.o_c : I.o_c; // channels written per pixel
  int o_pix = I.o_pix ? I.o_pix : out_c;
  int b_pix = I.b_pix ? I.b_pix : I.o_c;
  d.a_buf = I.a_buf;
  d.a_first = from_in ? ((int)I.d_page << 16) + I.a_base : I.a_base + I.a_off / NPE_P;
  d.a_step = from_in ? 1 : a_pix / NPE_P;
  d.a_h = I.a_h;
  d.a_w = I.a_w;
  d.stride_h = I.sh;
  d.stride_w = I.sw;
  d.pad_t = I.pad_t;
  d.pad_l = I.pad_l;
  d.pad_const = (I.pad_mode == NPE_PAD_CONST);
  if (d.up) { // input steps of one pixel, taken every second output pixel
    d.stride_h = d.stride_w = 1;
    d.kh = d.kw = 1;
  }
  d.a_row_step = d.stride_h * I.a_w * d.a_step;
  d.a_col_step = d.stride_w * d.a_step;
  d.a_line_step = I.a_w * d.a_step;
  d.kw_c = from_in ? (d.kw + NPE_IN_PPW - 1) / NPE_IN_PPW : d.kw;
  d.a_kstep = from_in ? NPE_IN_PPW : d.a_step;
  d.w_per_out = d.kh * d.kw_c * d.cin_g;
  d.a_signed = I.a_signed;
  d.b_buf = I.b_buf;
  d.b_first = I.b_base + I.b_off / NPE_P;
  d.b_step = b_pix / NPE_P;
  d.o_buf = I.o_buf;
  d.o_first = I.o_base + I.o_off / NPE_P;
  d.o_step = o_pix / NPE_P;
  // A view in D (DRAM): 32-bit word address, high half in d_page.
  if (I.a_buf == NPE_BUF_D)
    d.a_first += (int)I.d_page << 16;
  if (I.o_buf == NPE_BUF_D)
    d.o_first += (int)I.d_page << 16;

  // Output range of the type, then ReLU raises the lower bound to 0.
  int bits = I.o_bits;
  d.lo = I.o_signed ? -(1 << (bits - 1)) : 0;
  d.hi = I.o_signed ? (1 << (bits - 1)) - 1 : (1 << bits) - 1;
  if ((I.act == NPE_ACT_RELU || I.act == NPE_ACT_RELU6) && d.lo < 0)
    d.lo = 0;
  if (I.act == NPE_ACT_RELU6 && I.act_max < d.hi)
    d.hi = I.act_max; // quantized 6.0
  d.w_base = I.w_base;
  d.q_base = I.q_base;
  d.w_stream = NPE_W_RING && I.w_stream;
  // GAP runs on the window unit as one H x W window of weight 1, one channel
  // word per group (npe_dwconv.h).
  if (d.run_gap) {
    d.kh = I.a_h;
    d.kw = I.a_w;
    d.out_h = d.out_w = 1;
    d.stride_h = d.stride_w = 1;
    d.pad_t = d.pad_l = 0;
    d.ch_g = d.cout_w;
  }
  return d;
}

#endif // NPE_DECODE_H_
