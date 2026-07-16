// yvvyee: CoeffFirTrainer.cpp - see CoeffFirTrainer.h for the design notes.
#include "CoeffFirTrainer.h"

#ifdef USE_NN_ME

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace F = torch::nn::functional;

// yvvyee: ECM luma 12-tap interpolation filter for the 16 1/16-pel phases, x256
// yvvyee: (exact copy of InterpolationFilter::m_lumaFilter12, IF_12TAP). Using
// yvvyee: ECM's real MC filter as the base makes the zero-initialised policy
// yvvyee: start at exact ECM parity. Centre tap index is 5 (offsets -5..+6).
static const int s_ecmLuma12x256[16][12] = {
  {    0,    0,    0,    0,    0,  256,    0,    0,    0,    0,    0,    0 },
  {   -1,    2,   -3,    6,  -14,  254,   16,   -7,    4,   -2,    1,    0 },
  {   -1,    3,   -7,   12,  -26,  249,   35,  -15,    8,   -4,    2,    0 },
  {   -2,    5,   -9,   17,  -36,  241,   54,  -22,   12,   -6,    3,   -1 },
  {   -2,    5,  -11,   21,  -43,  230,   75,  -29,   15,   -8,    4,   -1 },
  {   -2,    6,  -13,   24,  -48,  216,   97,  -36,   19,  -10,    4,   -1 },
  {   -2,    7,  -14,   25,  -51,  200,  119,  -42,   22,  -12,    5,   -1 },
  {   -2,    7,  -14,   26,  -51,  181,  140,  -46,   24,  -13,    6,   -2 },
  {   -2,    6,  -13,   25,  -50,  162,  162,  -50,   25,  -13,    6,   -2 },
  {   -2,    6,  -13,   24,  -46,  140,  181,  -51,   26,  -14,    7,   -2 },
  {   -1,    5,  -12,   22,  -42,  119,  200,  -51,   25,  -14,    7,   -2 },
  {   -1,    4,  -10,   19,  -36,   97,  216,  -48,   24,  -13,    6,   -2 },
  {   -1,    4,   -8,   15,  -29,   75,  230,  -43,   21,  -11,    5,   -2 },
  {   -1,    3,   -6,   12,  -22,   54,  241,  -36,   17,   -9,    5,   -2 },
  {    0,    2,   -4,    8,  -15,   35,  249,  -26,   12,   -7,    3,   -1 },
  {    0,    1,   -2,    4,   -7,   16,  254,  -14,    6,   -3,    2,   -1 },
};

// yvvyee: routing switch definition (see header); OFF keeps the encoder bit-exact
thread_local int g_nnifInterpMode = NNIF_INTERP_OFF;

static double envDouble(const char* name, double defVal)
{
  const char* p = std::getenv(name);
  return (p && p[0]) ? std::atof(p) : defVal;
}

CoeffFirNetImpl::CoeffFirNetImpl()
{
  m_c1 = register_module("c1", torch::nn::Conv2d(torch::nn::Conv2dOptions(5, 32, 1)));
  m_c2 = register_module("c2", torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 32, 1)));
  m_c3 = register_module("c3", torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 2 * NNIF_KTAP, 1)));
  // yvvyee: zero-init the output layer so taps start EXACTLY at ECM's 12-tap filter
  torch::nn::init::zeros_(m_c3->weight);
  torch::nn::init::zeros_(m_c3->bias);

  torch::Tensor dctif = torch::zeros({ 16, NNIF_KTAP }, torch::kFloat);
  for (int p = 0; p < 16; p++)
  {
    for (int t = 0; t < NNIF_KTAP; t++)
    {
      dctif[p][t] = (float) s_ecmLuma12x256[p][t] / 256.0f;
    }
  }
  m_dctif = register_buffer("dctif", dctif);

  // yvvyee: fixed Sobel kernels; the descriptor stays NN-free so it can index a LUT
  const float sx[9] = { -1, 0, 1, -2, 0, 2, -1, 0, 1 };
  torch::Tensor sobel = torch::zeros({ 2, 1, 3, 3 }, torch::kFloat);
  for (int i = 0; i < 3; i++)
  {
    for (int j = 0; j < 3; j++)
    {
      sobel[0][0][i][j] = sx[i * 3 + j] / 8.0f;
      sobel[1][0][i][j] = sx[j * 3 + i] / 8.0f;   // yvvyee: sy = sx transposed
    }
  }
  m_sobel = register_buffer("sobel", sobel);
}

std::pair<torch::Tensor, torch::Tensor> CoeffFirNetImpl::taps(const torch::Tensor& patch,
                                                              double qpNorm, int fy, int fx,
                                                              int h, int w)
{
  // yvvyee: descriptor at each output pixel = Sobel at the co-located integer
  // yvvyee: sample, i.e. patch position (y+5, x+5); conv output (i,j) sits at
  // yvvyee: patch centre (i+1, j+1), so slice rows/cols [4, 4+h) x [4, 4+w).
  const int c = NNIF_CENTER - 1;
  torch::Tensor g  = torch::conv2d(patch, m_sobel);
  torch::Tensor gx = g.slice(1, 0, 1).slice(2, c, c + h).slice(3, c, c + w);
  torch::Tensor gy = g.slice(1, 1, 2).slice(2, c, c + h).slice(3, c, c + w);
  torch::Tensor gmag = torch::clamp(torch::sqrt(gx * gx + gy * gy + 1e-8) / 255.0, 0.0, 1.0);
  torch::Tensor gori = torch::atan2(gy, gx) / M_PI;

  auto opts = patch.options();
  torch::Tensor qpm = torch::full({ 1, 1, h, w }, qpNorm, opts);
  torch::Tensor fym = torch::full({ 1, 1, h, w }, fy / 15.0, opts);
  torch::Tensor fxm = torch::full({ 1, 1, h, w }, fx / 15.0, opts);
  torch::Tensor inp = torch::cat({ gmag, gori, qpm, fym, fxm }, 1);

  auto d = residuals(inp);
  torch::Tensor baseV = m_dctif[fy].view({ 1, NNIF_KTAP, 1, 1 });
  torch::Tensor baseH = m_dctif[fx].view({ 1, NNIF_KTAP, 1, 1 });
  return { baseV + d.first, baseH + d.second };
}

std::pair<torch::Tensor, torch::Tensor> CoeffFirNetImpl::residuals(const torch::Tensor& inp)
{
  torch::Tensor d  = m_c3(torch::relu(m_c2(torch::relu(m_c1(inp)))));   // (1,24,H,W)
  torch::Tensor dV = d.slice(1, 0, NNIF_KTAP);
  torch::Tensor dH = d.slice(1, NNIF_KTAP, 2 * NNIF_KTAP);
  // yvvyee: constrain residuals to the zero-sum subspace so the filter keeps
  // yvvyee: unity DC gain (every ECM tap row sums to 256); without this, tap
  // yvvyee: deviations act as a brightness scale error that dominates the RD.
  dV = dV - dV.mean(1, true);
  dH = dH - dH.mean(1, true);
  return { dV, dH };
}

torch::Tensor CoeffFirNetImpl::applyTaps(const torch::Tensor& patch,
                                         const torch::Tensor& tapsV,
                                         const torch::Tensor& tapsH, int h, int w)
{
  // yvvyee: pred(y,x) = sum_{i,j} tapsV[i](y,x) * tapsH[j](y,x) * patch(y+i, x+j)
  // yvvyee: (12x12 support; float, so vertical/horizontal order is immaterial).
  // yvvyee: unfold channel order for 1 input channel is row-major ky*12+kx,
  // yvvyee: matching the (V,H) outer-product reshape below.
  const int k2 = NNIF_KTAP * NNIF_KTAP;
  torch::Tensor cols = F::unfold(patch, F::UnfoldFuncOptions({ NNIF_KTAP, NNIF_KTAP }));
  cols = cols.view({ 1, k2, h, w });
  torch::Tensor wgt = (tapsV.unsqueeze(2) * tapsH.unsqueeze(1)).reshape({ 1, k2, h, w });
  return (wgt * cols).sum(1);                                            // (1,h,w)
}

CoeffFirTrainer& CoeffFirTrainer::instance()
{
  static CoeffFirTrainer inst;
  return inst;
}

CoeffFirTrainer::CoeffFirTrainer()
{
  const char* dir = std::getenv("NNIF_TRAIN");
  m_trainOn = (dir != nullptr && dir[0] != '\0');
  if (m_trainOn)
  {
    m_dir = dir;
    std::filesystem::create_directories(m_dir);
  }
  m_sigma     = envDouble("NNIF_SIGMA", 0.02);
  m_lr        = envDouble("NNIF_LR", 1e-4);
  m_ckptEvery = (int64_t) envDouble("NNIF_CKPT_EVERY", 2000);
  const double prob = envDouble("NNIF_PROB", 0.25);
  m_probeInterval   = std::max(1, (int) std::lround(1.0 / std::max(prob, 1e-3)));

  m_net = CoeffFirNet();
  loadCheckpoint();   // yvvyee: resume across sequences when a checkpoint exists
  m_opt = std::make_unique<torch::optim::Adam>(m_net->parameters(),
                                               torch::optim::AdamOptions(m_lr));
  if (m_trainOn)
  {
    std::fprintf(stderr, "[NNIF TRAIN] dir=%s sigma=%.4f lr=%.2e ckptEvery=%lld\n",
                 m_dir.c_str(), m_sigma, m_lr, (long long) m_ckptEvery);
  }
}

bool CoeffFirTrainer::trainEnabled() { return m_trainOn; }

bool CoeffFirTrainer::predictBlock(const int16_t* ref, int refStride, int w, int h,
                                   int fy, int fx, int qp, int bitDepth, bool sample,
                                   float* pred)
{
  std::lock_guard<std::mutex> lock(m_mutex);
  const int hp = h + NNIF_MARGIN, wp = w + NNIF_MARGIN;
  const double maxVal = (double) ((1 << bitDepth) - 1);
  const double toN    = 255.0 / maxVal;    // yvvyee: model works in [0,255] domain

  std::vector<float> buf((size_t) hp * wp);
  for (int y = 0; y < hp; y++)
  {
    for (int x = 0; x < wp; x++)
    {
      buf[(size_t) y * wp + x] = (float) (ref[(size_t) y * refStride + x] * toN);
    }
  }
  torch::Tensor patch = torch::from_blob(buf.data(), { 1, 1, hp, wp }, torch::kFloat).clone();

  const double qpNorm = qp / 63.0;
  torch::Tensor out;
  if (!sample)
  {
    torch::NoGradGuard ng;
    auto tv = m_net->taps(patch, qpNorm, fy, fx, h, w);
    out = CoeffFirNetImpl::applyTaps(patch, tv.first, tv.second, h, w);
  }
  else
  {
    // yvvyee: Gaussian policy: one 8-dim perturbation per tap vector, shared
    // yvvyee: across the block's pixels; keep log pi for the REINFORCE update.
    auto mu = m_net->taps(patch, qpNorm, fy, fx, h, w);
    // yvvyee: exploration noise projected to zero-sum as well (DC-preserving policy)
    torch::Tensor epsV = torch::randn({ 1, NNIF_KTAP, 1, 1 }, patch.options());
    torch::Tensor epsH = torch::randn({ 1, NNIF_KTAP, 1, 1 }, patch.options());
    epsV = epsV - epsV.mean(1, true);
    epsH = epsH - epsH.mean(1, true);
    torch::Tensor aV = (mu.first  + m_sigma * epsV).detach();
    torch::Tensor aH = (mu.second + m_sigma * epsH).detach();
    torch::Tensor logp = -((aV - mu.first).pow(2) + (aH - mu.second).pow(2)).sum(1).mean()
                         / (2.0 * m_sigma * m_sigma);
    // yvvyee: accumulate log pi over the CU's sampled MC calls (bi-pred = 2)
    if (!m_hasPending)
    {
      m_pendingLogp  = logp;
      m_pendingCount = 1;
      m_hasPending   = true;
    }
    else
    {
      m_pendingLogp  = m_pendingLogp + logp;
      m_pendingCount++;
    }
    torch::NoGradGuard ng;
    out = CoeffFirNetImpl::applyTaps(patch, aV, aH, h, w);
  }

  out = (out / toN).contiguous();          // yvvyee: back to the original sample domain
  std::memcpy(pred, out.data_ptr<float>(), sizeof(float) * (size_t) h * w);
  return true;
}

void CoeffFirTrainer::update(double reward)
{
  std::lock_guard<std::mutex> lock(m_mutex);
  if (!m_hasPending)
  {
    return;
  }
  const double adv = std::max(-5.0, std::min(5.0,
                     (reward - m_rMean) / std::sqrt(std::max(m_rVar, 1e-8))));
  torch::Tensor loss = (m_pendingLogp / (double) std::max(m_pendingCount, 1)) * (-adv);
  m_opt->zero_grad();
  loss.backward();
  torch::nn::utils::clip_grad_norm_(m_net->parameters(), 1.0);
  m_opt->step();
  m_hasPending   = false;
  m_pendingCount = 0;

  // yvvyee: EMA baseline update AFTER using the pre-update baseline as advantage
  const double a   = 0.01;
  m_rMean          = (1 - a) * m_rMean + a * reward;
  const double dev = reward - m_rMean;
  m_rVar           = (1 - a) * m_rVar + a * dev * dev;
  m_updates++;
  if (reward > 0) { m_nnWins++; }

  ensureTelemetryOpen();
  if (m_csv.is_open())
  {
    m_csv << m_updates << ',' << reward << ',' << m_rMean << ','
          << std::sqrt(std::max(m_rVar, 0.0)) << ',' << adv << ',' << m_sigma << '\n';
  }
  if (m_ckptEvery > 0 && m_updates % m_ckptEvery == 0)
  {
    // yvvyee: checkpoint + LUT + telemetry flush happen HERE (while the process
    // yvvyee: is alive), never in the static destructor: at exit-handler time
    // yvvyee: libtorch's own globals are already torn down and any conv2d call
    // yvvyee: segfaults (confirmed by gdb), and an OOM kill would lose buffered
    // yvvyee: CSV rows. Losing at most ckptEvery-1 trailing updates is accepted.
    const std::string base = m_dir.empty() ? std::string(".") : m_dir;
    torch::save(m_net, base + "/nnif_ckpt.pt");
    dumpLutLocked(base + "/nnif_lut.bin");
    if (m_csv.is_open()) { m_csv.flush(); }
    if (m_dualCsv.is_open()) { m_dualCsv.flush(); }
  }
}

void CoeffFirTrainer::dropPending()
{
  std::lock_guard<std::mutex> lock(m_mutex);
  m_hasPending   = false;
  m_pendingCount = 0;
}

bool CoeffFirTrainer::probeGate()
{
  std::lock_guard<std::mutex> lock(m_mutex);
  return (m_probeCounter++ % m_probeInterval) == 0;
}

void CoeffFirTrainer::logDualRd(int poc, int x, int y, int w, int h, int qp,
                                uint64_t distDctif, uint64_t bitsDctif, double jDctif,
                                uint64_t distNn,    uint64_t bitsNn,    double jNn)
{
  std::lock_guard<std::mutex> lock(m_mutex);
  if (m_trainOn && !m_dualCsv.is_open())
  {
    m_dualCsv.open(m_dir + "/nnif_dual.csv", std::ios::app);
    if (m_dualCsv.tellp() == 0)
    {
      // yvvyee: fracBits are the estimator's scaled fractional bits; D is SSE distortion
      m_dualCsv << "poc,x,y,w,h,qp,distDctif,fracBitsDctif,jDctif,distNn,fracBitsNn,jNn\n";
    }
  }
  if (m_dualCsv.is_open())
  {
    m_dualCsv << poc << ',' << x << ',' << y << ',' << w << ',' << h << ',' << qp << ','
              << distDctif << ',' << bitsDctif << ',' << jDctif << ','
              << distNn    << ',' << bitsNn    << ',' << jNn    << '\n';
  }
}

void CoeffFirTrainer::ensureTelemetryOpen()
{
  if (m_trainOn && !m_csv.is_open())
  {
    m_csv.open(m_dir + "/nnif_updates.csv", std::ios::app);
    if (m_csv.tellp() == 0)
    {
      m_csv << "update,reward,rewardEMA,rewardStd,advantage,sigma\n";
    }
  }
}

void CoeffFirTrainer::saveCheckpoint()
{
  std::lock_guard<std::mutex> lock(m_mutex);
  const std::string path = (m_dir.empty() ? std::string(".") : m_dir) + "/nnif_ckpt.pt";
  torch::save(m_net, path);
  std::fprintf(stderr, "[NNIF TRAIN] checkpoint saved: %s (updates=%lld)\n",
               path.c_str(), (long long) m_updates);
}

bool CoeffFirTrainer::loadCheckpoint()
{
  const std::string path = (m_dir.empty() ? std::string(".") : m_dir) + "/nnif_ckpt.pt";
  if (!std::filesystem::exists(path))
  {
    return false;
  }
  try
  {
    torch::load(m_net, path);
    std::fprintf(stderr, "[NNIF TRAIN] checkpoint loaded: %s\n", path.c_str());
    return true;
  }
  catch (const std::exception& e)
  {
    std::fprintf(stderr, "[NNIF TRAIN] checkpoint load failed (%s): %s\n", path.c_str(), e.what());
    return false;
  }
}

CoeffFirTrainer::~CoeffFirTrainer()
{
  // yvvyee: NO torch calls here. This destructor runs from the exit handlers,
  // yvvyee: after libtorch's own globals may already be destroyed; torch::save
  // yvvyee: or conv2d at this point segfaults (gdb-confirmed). Checkpoint and
  // yvvyee: LUT are persisted periodically inside update() instead.
  if (m_trainOn && m_updates > 0)
  {
    std::fprintf(stderr,
      "[NNIF TRAIN] exit: updates=%lld NN_win=%.2f%% rewardEMA=%.3f (ckpt/LUT saved every %lld updates in %s)\n",
      (long long) m_updates, m_updates ? 100.0 * m_nnWins / m_updates : 0.0,
      m_rMean, (long long) m_ckptEvery, m_dir.c_str());
  }
  if (m_csv.is_open()) { m_csv.close(); }
  if (m_dualCsv.is_open()) { m_dualCsv.close(); }
}

void CoeffFirTrainer::dumpLut(const std::string& path)
{
  std::lock_guard<std::mutex> lock(m_mutex);
  dumpLutLocked(path);
}

void CoeffFirTrainer::dumpLutLocked(const std::string& path)
{
  torch::NoGradGuard ng;

  // yvvyee: one forward over the whole grid: rows enumerate (gmag, gori, qp)
  // yvvyee: bin centres, columns enumerate the 256 (fy,fx) phases.
  const int NB = NNIF_LUT_NG * NNIF_LUT_NO * NNIF_LUT_NQ;
  torch::Tensor inp = torch::zeros({ 1, 5, NB, NNIF_LUT_NPHASE }, torch::kFloat);
  auto a = inp.accessor<float, 4>();
  for (int g = 0; g < NNIF_LUT_NG; g++)
  {
    for (int o = 0; o < NNIF_LUT_NO; o++)
    {
      for (int q = 0; q < NNIF_LUT_NQ; q++)
      {
        const int row = (g * NNIF_LUT_NO + o) * NNIF_LUT_NQ + q;
        for (int p = 0; p < NNIF_LUT_NPHASE; p++)
        {
          a[0][0][row][p] = (g + 0.5f) / NNIF_LUT_NG;
          a[0][1][row][p] = -1.0f + 2.0f * (o + 0.5f) / NNIF_LUT_NO;
          a[0][2][row][p] = NNIF_LUT_QP[q] / 63.0f;
          a[0][3][row][p] = (p >> 4) / 15.0f;
          a[0][4][row][p] = (p & 15) / 15.0f;
        }
      }
    }
  }
  auto d = m_net->residuals(inp);                       // yvvyee: same path as taps()
  torch::Tensor dV = d.first.contiguous(), dH = d.second.contiguous();
  auto av = dV.accessor<float, 4>(), ah = dH.accessor<float, 4>();

  std::vector<int16_t> lut((size_t) NB * NNIF_LUT_NPHASE * 2 * NNIF_KTAP);
  auto dctifAcc = m_net->m_dctif.accessor<float, 2>();
  for (int row = 0; row < NB; row++)
  {
    for (int p = 0; p < NNIF_LUT_NPHASE; p++)
    {
      int16_t* out = lut.data() + ((size_t) row * NNIF_LUT_NPHASE + p) * 2 * NNIF_KTAP;
      const int fy = p >> 4, fx = p & 15;
      int sumV = 0, sumH = 0;
      for (int t = 0; t < NNIF_KTAP; t++)
      {
        const int qv = (int) std::lround((dctifAcc[fy][t] + av[0][t][row][p]) * 256.0);
        const int qh = (int) std::lround((dctifAcc[fx][t] + ah[0][t][row][p]) * 256.0);
        out[t]             = (int16_t) qv;
        out[NNIF_KTAP + t] = (int16_t) qh;
        sumV += qv;
        sumH += qh;
      }
      // yvvyee: force exact unity DC gain after rounding (centre-tap correction)
      out[NNIF_CENTER]             = (int16_t) (out[NNIF_CENTER] + (256 - sumV));
      out[NNIF_KTAP + NNIF_CENTER] = (int16_t) (out[NNIF_KTAP + NNIF_CENTER] + (256 - sumH));
    }
  }

  std::ofstream f(path, std::ios::binary);
  const char magic[4] = { 'N', 'L', 'U', 'T' };
  const int32_t hdr[5] = { 1, NNIF_LUT_NG, NNIF_LUT_NO, NNIF_LUT_NQ, NNIF_KTAP };
  f.write(magic, 4);
  f.write((const char*) hdr, sizeof(hdr));
  f.write((const char*) NNIF_LUT_QP, sizeof(NNIF_LUT_QP));
  f.write((const char*) lut.data(), (std::streamsize) (lut.size() * sizeof(int16_t)));
  std::fprintf(stderr, "[NNIF LUT] dumped %zu entries (%zu bytes) to %s\n",
               lut.size() / (2 * NNIF_KTAP), lut.size() * sizeof(int16_t), path.c_str());
}

NnifLut& NnifLut::instance()
{
  static NnifLut inst;
  return inst;
}

bool NnifLut::enabled()
{
  std::call_once(m_onceFlag, [this]()
  {
    const char* p = std::getenv("NNIF_LUT");
    if (p == nullptr || p[0] == '\0')
    {
      return;
    }
    std::ifstream f(p, std::ios::binary);
    char magic[4];
    int32_t hdr[5];
    int32_t qpc[NNIF_LUT_NQ];
    f.read(magic, 4);
    f.read((char*) hdr, sizeof(hdr));
    f.read((char*) qpc, sizeof(qpc));
    if (!f.good() || std::memcmp(magic, "NLUT", 4) != 0 || hdr[0] != 1
        || hdr[1] != NNIF_LUT_NG || hdr[2] != NNIF_LUT_NO || hdr[3] != NNIF_LUT_NQ
        || hdr[4] != NNIF_KTAP)
    {
      std::fprintf(stderr, "[NNIF LUT] invalid or mismatching LUT file: %s\n", p);
      return;
    }
    const size_t n = (size_t) NNIF_LUT_NG * NNIF_LUT_NO * NNIF_LUT_NQ
                   * NNIF_LUT_NPHASE * 2 * NNIF_KTAP;
    m_taps.resize(n);
    f.read((char*) m_taps.data(), (std::streamsize) (n * sizeof(int16_t)));
    if (!f.good())
    {
      std::fprintf(stderr, "[NNIF LUT] truncated LUT file: %s\n", p);
      m_taps.clear();
      return;
    }
    m_on = true;
    std::fprintf(stderr, "[NNIF LUT] loaded %s (NN-free interpolation active)\n", p);
  });
  return m_on;
}

void NnifLut::predictBlock(const int16_t* ref, int refStride, int w, int h,
                           int fy, int fx, int qp, int bitDepth, float* pred) const
{
  const float toN   = 255.0f / (float) ((1 << bitDepth) - 1);
  const int   phase = fy * 16 + fx;
  const int   qBin  = nnifQpBin(qp);

  for (int y = 0; y < h; y++)
  {
    for (int x = 0; x < w; x++)
    {
      // yvvyee: fixed Sobel descriptor at the co-located integer sample (patch
      // yvvyee: position (y+5, x+5)), matching the training-side conv exactly
      const int16_t* c = ref + (size_t) (y + NNIF_CENTER) * refStride + (x + NNIF_CENTER);
      const float p00 = c[-refStride - 1], p01 = c[-refStride], p02 = c[-refStride + 1];
      const float p10 = c[-1],                                  p12 = c[1];
      const float p20 = c[refStride - 1],  p21 = c[refStride],  p22 = c[refStride + 1];
      const float gx = (-p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22) * toN / 8.0f;
      const float gy = (-p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22) * toN / 8.0f;
      const float gmagN = std::sqrt(gx * gx + gy * gy) / 255.0f;
      const float goriN = std::atan2(gy, gx) / (float) M_PI;

      const int16_t* t = taps(nnifGmagBin(gmagN < 1.0f ? gmagN : 1.0f),
                              nnifGoriBin(goriN), qBin, phase);
      // yvvyee: integer 12x12 separable filter, x256 fixed point per direction
      int64_t acc = 0;
      for (int j = 0; j < NNIF_KTAP; j++)
      {
        int32_t tmp = 0;
        for (int i = 0; i < NNIF_KTAP; i++)
        {
          tmp += (int32_t) t[i] * ref[(size_t) (y + i) * refStride + (x + j)];
        }
        acc += (int64_t) t[NNIF_KTAP + j] * tmp;
      }
      pred[(size_t) y * w + x] = (float) acc / 65536.0f;   // yvvyee: / 256^2
    }
  }
}

int CoeffFirTrainer::selfTest()
{
  setenv("NNIF_TRAIN", "nnif_selftest_out", 1);
  std::filesystem::create_directories("nnif_selftest_out");
  CoeffFirTrainer& tr = instance();
  int fails = 0;

  // yvvyee: deterministic pseudo-random 10-bit patch (no external RNG deps)
  const int w = 16, h = 16, hp = h + NNIF_MARGIN, wp = w + NNIF_MARGIN, bd = 10;
  std::vector<int16_t> ref((size_t) hp * wp);
  uint32_t s = 12345;
  for (auto& v : ref)
  {
    s = s * 1664525u + 1013904223u;
    v = (int16_t) ((s >> 16) & 1023);
  }

  // yvvyee: 1) zero-init parity: prediction must equal ECM's plain 12-tap filter
  const int phases[4][2] = { { 0, 8 }, { 8, 0 }, { 8, 8 }, { 5, 11 } };
  std::vector<float> pred((size_t) h * w);
  for (auto& ph : phases)
  {
    const int fy = ph[0], fx = ph[1];
    tr.predictBlock(ref.data(), wp, w, h, fy, fx, 32, bd, false, pred.data());
    double maxDiff = 0.0;
    for (int y = 0; y < h; y++)
    {
      for (int x = 0; x < w; x++)
      {
        double acc = 0.0;
        for (int i = 0; i < NNIF_KTAP; i++)
        {
          for (int j = 0; j < NNIF_KTAP; j++)
          {
            acc += (s_ecmLuma12x256[fy][i] / 256.0) * (s_ecmLuma12x256[fx][j] / 256.0)
                 * ref[(size_t) (y + i) * wp + (x + j)];
          }
        }
        maxDiff = std::max(maxDiff, std::abs(acc - pred[(size_t) y * w + x]));
      }
    }
    const bool ok = maxDiff < 5e-3;
    std::fprintf(stderr, "[NNIF SELFTEST] ECM 12-tap parity fy=%d fx=%d maxDiff=%.2e %s\n",
                 fy, fx, maxDiff, ok ? "PASS" : "FAIL");
    if (!ok) { fails++; }
  }

  // yvvyee: 2) LUT bake/load roundtrip at zero-init: the baked LUT must be the
  // yvvyee: exact ECM 12-tap table, so the integer LUT path must match DCTIF
  tr.dumpLut("nnif_selftest_out/lut.bin");
  setenv("NNIF_LUT", "nnif_selftest_out/lut.bin", 1);
  NnifLut& lutRef = NnifLut::instance();
  if (!lutRef.enabled())
  {
    std::fprintf(stderr, "[NNIF SELFTEST] LUT load FAIL\n");
    fails++;
  }
  else
  {
    lutRef.predictBlock(ref.data(), wp, w, h, 8, 8, 32, bd, pred.data());
    double maxDiff = 0.0;
    for (int y = 0; y < h; y++)
    {
      for (int x = 0; x < w; x++)
      {
        double acc = 0.0;
        for (int i = 0; i < NNIF_KTAP; i++)
        {
          for (int j = 0; j < NNIF_KTAP; j++)
          {
            acc += (s_ecmLuma12x256[8][i] / 256.0) * (s_ecmLuma12x256[8][j] / 256.0)
                 * ref[(size_t) (y + i) * wp + (x + j)];
          }
        }
        maxDiff = std::max(maxDiff, std::abs(acc - pred[(size_t) y * w + x]));
      }
    }
    const bool ok = maxDiff < 1e-3;
    std::fprintf(stderr, "[NNIF SELFTEST] LUT zero-init DCTIF parity maxDiff=%.2e %s\n",
                 maxDiff, ok ? "PASS" : "FAIL");
    if (!ok) { fails++; }
  }

  // yvvyee: 3) one policy-gradient step moves the zero-initialised output layer
  tr.predictBlock(ref.data(), wp, w, h, 8, 8, 32, bd, true, pred.data());
  tr.update(1.0);
  const double c3norm = tr.m_net->m_c3->weight.abs().sum().item<double>();
  const bool moved = c3norm > 0.0;
  std::fprintf(stderr, "[NNIF SELFTEST] PG step |c3|=%.3e %s\n", c3norm, moved ? "PASS" : "FAIL");
  if (!moved) { fails++; }

  // yvvyee: 3) checkpoint roundtrip: saved params reload identically
  tr.saveCheckpoint();
  CoeffFirNet net2;
  torch::load(net2, std::string("nnif_selftest_out/nnif_ckpt.pt"));
  double pdiff = 0.0;
  auto p1 = tr.m_net->parameters(), p2 = net2->parameters();
  for (size_t i = 0; i < p1.size(); i++)
  {
    pdiff = std::max(pdiff, (p1[i] - p2[i]).abs().max().item<double>());
  }
  const bool rt = pdiff < 1e-7;
  std::fprintf(stderr, "[NNIF SELFTEST] checkpoint roundtrip maxParamDiff=%.2e %s\n",
               pdiff, rt ? "PASS" : "FAIL");
  if (!rt) { fails++; }

  std::fprintf(stderr, "[NNIF SELFTEST] %s (%d failure(s))\n", fails ? "FAIL" : "ALL PASS", fails);
  return fails ? 1 : 0;
}

#endif // USE_NN_ME
