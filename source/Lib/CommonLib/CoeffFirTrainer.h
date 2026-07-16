// yvvyee: CoeffFirTrainer.h - in-encoder trainable coefficient-prediction
// yvvyee: fractional interpolation filter (DCTIF + learned residual taps).
// yvvyee:
// yvvyee: The model predicts, per output pixel, a 12-tap separable filter as
// yvvyee: ECM-DCTIF12(phase) + delta(descriptor, QP, phase). The base equals
// yvvyee: ECM's actual luma MC filter (InterpolationFilter::m_lumaFilter12),
// yvvyee: so the zero-initialised policy starts at exact ECM parity, not at a
// yvvyee: weaker 8-tap baseline. The descriptor is
// yvvyee: a fixed (NN-free) Sobel gradient magnitude/orientation. Because the
// yvvyee: descriptor is low-dimensional and quantizable, the trained mapping
// yvvyee: can be exhaustively enumerated into a LUT for NN-free deployment.
// yvvyee:
// yvvyee: Training happens INSIDE the encoder: for each fractional-pel block the
// yvvyee: encoder evaluates both the NN-tap prediction and the DCTIF prediction
// yvvyee: under the real RD cost (D + lambda*R), and the RD difference is fed
// yvvyee: back as a scalar reward. The full coding pipeline (transform, quant,
// yvvyee: CABAC) is non-differentiable, so the update is a policy gradient
// yvvyee: (REINFORCE): taps are sampled from a Gaussian policy centred on the
// yvvyee: predicted taps, and only log pi is backpropagated, weighted by the
// yvvyee: reward advantage. The last MLP layer is zero-initialised, so the
// yvvyee: policy starts exactly at DCTIF and only moves where reward says the
// yvvyee: real RD improves. There is NO anchor penalty pulling back to DCTIF.
#pragma once

#ifdef USE_NN_ME

#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>

// yvvyee: libtorch's C10 headers redefine CHECK (1-arg) conflicting with ECM's
// yvvyee: 2-arg CHECK; save/restore around the torch includes (PyTorchHelper pattern).
#pragma push_macro("CHECK")
#undef CHECK
#include <torch/torch.h>
#pragma pop_macro("CHECK")

// yvvyee: filter geometry shared by the trainer, the MC hook and the LUT path
constexpr int NNIF_KTAP   = 12;   // yvvyee: taps per direction (ECM 12-tap luma IF)
constexpr int NNIF_CENTER = 5;    // yvvyee: centre tap index (offsets -5..+6)
constexpr int NNIF_MARGIN = 11;   // yvvyee: patch margin = KTAP - 1

// yvvyee: LUT quantisation grid over the (descriptor, QP, phase) space
constexpr int NNIF_LUT_NG = 8;                        // yvvyee: gradient-magnitude bins
constexpr int NNIF_LUT_NO = 8;                        // yvvyee: gradient-orientation bins
constexpr int NNIF_LUT_NQ = 4;                        // yvvyee: QP bins
constexpr int NNIF_LUT_QP[NNIF_LUT_NQ] = { 24, 32, 40, 48 };   // yvvyee: bin centres
constexpr int NNIF_LUT_NPHASE = 256;                  // yvvyee: (fy,fx) 16x16

// yvvyee: bin mappings shared by the C++ bake and the LUT lookup (must match!)
inline int nnifGmagBin(float gmagN)
{
  const int b = (int) (gmagN * NNIF_LUT_NG);
  return b < 0 ? 0 : (b >= NNIF_LUT_NG ? NNIF_LUT_NG - 1 : b);
}
inline int nnifGoriBin(float goriN)   // yvvyee: goriN in [-1,1]
{
  const int b = (int) ((goriN + 1.0f) * 0.5f * NNIF_LUT_NO);
  return b < 0 ? 0 : (b >= NNIF_LUT_NO ? NNIF_LUT_NO - 1 : b);
}
inline int nnifQpBin(int qp)
{
  int best = 0, bestD = 1 << 30;
  for (int i = 0; i < NNIF_LUT_NQ; i++)
  {
    const int d = qp > NNIF_LUT_QP[i] ? qp - NNIF_LUT_QP[i] : NNIF_LUT_QP[i] - qp;
    if (d < bestD) { bestD = d; best = i; }
  }
  return best;
}

// yvvyee: per-thread routing switch for the luma fractional MC inside
// yvvyee: xPredInterBlk. The EncCu dual-RD pass turns it on around its second
// yvvyee: (NN) prediction+RD evaluation and off again; default OFF leaves the
// yvvyee: encoder bit-exact.
enum NnifInterpMode
{
  NNIF_INTERP_OFF    = 0,
  NNIF_INTERP_SAMPLE = 1,   // yvvyee: taps drawn from the Gaussian policy (training)
  NNIF_INTERP_MEAN   = 2,   // yvvyee: deterministic mean taps (evaluation)
};
extern thread_local int g_nnifInterpMode;

// yvvyee: network: [gmag, gori, qp, fy, fx] (5 ch, per pixel) -> 24 tap residuals
// yvvyee: (12 vertical + 12 horizontal), all 1x1 convs so it is a per-pixel MLP.
struct CoeffFirNetImpl : torch::nn::Module
{
  CoeffFirNetImpl();

  // yvvyee: mean taps for one block at 1/16-pel phase (fy,fx).
  // yvvyee: patch: (1,1,h+11,w+11) float, sample domain [0,255]; returns
  // yvvyee: (tapsV, tapsH) each (1,12,h,w) = ECM-DCTIF12(phase) + predicted residual.
  std::pair<torch::Tensor, torch::Tensor> taps(const torch::Tensor& patch,
                                               double qpNorm, int fy, int fx,
                                               int h, int w);

  // yvvyee: MLP + zero-sum projection on a prebuilt 5-channel input; the single
  // yvvyee: definition shared by taps() and the LUT bake so they cannot diverge.
  std::pair<torch::Tensor, torch::Tensor> residuals(const torch::Tensor& inp);

  // yvvyee: apply spatially-varying separable 12x12 taps to the padded patch.
  static torch::Tensor applyTaps(const torch::Tensor& patch,
                                 const torch::Tensor& tapsV,
                                 const torch::Tensor& tapsH, int h, int w);

  torch::nn::Conv2d m_c1{ nullptr }, m_c2{ nullptr }, m_c3{ nullptr };
  torch::Tensor     m_dctif;   // yvvyee: (16,12) ECM luma 12-tap filter / 256
  torch::Tensor     m_sobel;   // yvvyee: (2,1,3,3) fixed descriptor kernels
};
TORCH_MODULE(CoeffFirNet);

class CoeffFirTrainer
{
public:
  static CoeffFirTrainer& instance();

  // yvvyee: true when env NNIF_TRAIN=<out_dir> is set (training-while-encoding)
  bool trainEnabled();

  // yvvyee: predict one luma block at 1/16-pel phase (fy,fx in 0..15).
  // yvvyee: ref points at the top-left of a padded integer-pel patch of size
  // yvvyee: (h+11)x(w+11) with row stride refStride; patch element (5,5) is the
  // yvvyee: integer sample co-located with output pixel (0,0). pred receives
  // yvvyee: h*w floats in the original sample domain (caller rounds/clips).
  // yvvyee: sample=true draws taps from the Gaussian policy and keeps the
  // yvvyee: log-prob graph pending for the next update() call.
  bool predictBlock(const int16_t* ref, int refStride, int w, int h,
                    int fy, int fx, int qp, int bitDepth, bool sample, float* pred);

  // yvvyee: REINFORCE step on the pending sampled block. reward = J_DCTIF - J_NN
  // yvvyee: (positive when the NN taps beat DCTIF under the real RD cost).
  void update(double reward);

  // yvvyee: discard the pending log-prob (probe aborted / RD invalid)
  void dropPending();

  // yvvyee: deterministic 1-in-N gate for the dual-RD probe (env NNIF_PROB)
  bool probeGate();

  // yvvyee: per-probe telemetry with R and D recorded SEPARATELY for both arms
  void logDualRd(int poc, int x, int y, int w, int h, int qp,
                 uint64_t distDctif, uint64_t bitsDctif, double jDctif,
                 uint64_t distNn,    uint64_t bitsNn,    double jNn);

  void saveCheckpoint();
  bool loadCheckpoint();

  // yvvyee: enumerate the full (descriptor, QP, phase) grid through the trained
  // yvvyee: MLP and write the integer-tap LUT (x256 fixed point, per-direction
  // yvvyee: sums forced to 256). Runs automatically at training exit; also
  // yvvyee: invocable standalone via env NNIF_DUMP_LUT.
  void dumpLut(const std::string& path);

  // yvvyee: standalone sanity test (env NNIF_SELFTEST): DCTIF parity at zero
  // yvvyee: init, a policy-gradient step, checkpoint roundtrip. Returns 0 on pass.
  static int selfTest();

  ~CoeffFirTrainer();

private:
  CoeffFirTrainer();
  void ensureTelemetryOpen();
  void dumpLutLocked(const std::string& path);   // yvvyee: caller holds m_mutex

  CoeffFirNet                          m_net{ nullptr };
  std::unique_ptr<torch::optim::Adam>  m_opt;
  std::mutex                           m_mutex;

  bool        m_trainOn = false;
  std::string m_dir;                 // yvvyee: NNIF_TRAIN output directory
  double      m_sigma  = 0.02;       // yvvyee: policy stddev (NNIF_SIGMA)
  double      m_lr     = 1e-4;       // yvvyee: Adam lr (NNIF_LR)
  int64_t     m_ckptEvery = 2000;    // yvvyee: checkpoint period (NNIF_CKPT_EVERY)

  // yvvyee: pending log-prob, ACCUMULATED over all sampled MC calls of one CU
  // yvvyee: (bi-pred issues two calls) until update() consumes it with one reward
  torch::Tensor m_pendingLogp;
  int           m_pendingCount = 0;
  bool          m_hasPending   = false;

  // yvvyee: EMA reward baseline / variance for advantage normalisation
  double  m_rMean = 0.0, m_rVar = 1.0;
  int64_t m_updates = 0, m_nnWins = 0;

  // yvvyee: dual-RD probe gating
  int64_t m_probeCounter  = 0;
  int     m_probeInterval = 4;       // yvvyee: from NNIF_PROB (default 0.25 -> every 4th)

  std::ofstream m_csv;               // yvvyee: per-update telemetry
  std::ofstream m_dualCsv;           // yvvyee: per-probe R/D-separated telemetry
};

// yvvyee: NN-free deployment path. Loads the baked LUT (env NNIF_LUT=<path>) and
// yvvyee: interpolates with integer taps looked up by the fixed Sobel descriptor.
// yvvyee: Lives in CommonLib, so the decoder shares the exact same code path.
class NnifLut
{
public:
  static NnifLut& instance();

  // yvvyee: true when env NNIF_LUT points at a loadable LUT file
  bool enabled();

  // yvvyee: same geometry contract as CoeffFirTrainer::predictBlock (patch with
  // yvvyee: element (5,5) co-located with output pixel (0,0)); pred receives h*w
  // yvvyee: floats in the original sample domain.
  void predictBlock(const int16_t* ref, int refStride, int w, int h,
                    int fy, int fx, int qp, int bitDepth, float* pred) const;

private:
  NnifLut() = default;
  const int16_t* taps(int gBin, int oBin, int qBin, int phase) const
  {
    const size_t idx = (((size_t) gBin * NNIF_LUT_NO + oBin) * NNIF_LUT_NQ + qBin)
                     * NNIF_LUT_NPHASE + phase;
    return m_taps.data() + idx * 2 * NNIF_KTAP;
  }

  std::once_flag       m_onceFlag;
  bool                 m_on = false;
  std::vector<int16_t> m_taps;       // yvvyee: [g][o][q][phase][24] x256 fixed point
};

#endif // USE_NN_ME
