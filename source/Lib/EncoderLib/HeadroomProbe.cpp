#include "HeadroomProbe.h"

#include <cstdlib>
#include <cstdio>

// yvvyee: single global probe instance
NnmeHeadroomProbe g_nnmeHeadroom;

bool NnmeHeadroomProbe::enabled()
{
  // yvvyee: resolve the env var exactly once, thread-safely (fractional-ME may
  // yvvyee: run on multiple threads), avoiding a data race on m_on/m_path.
  std::call_once(m_onceFlag, [this]() {
    const char* p = std::getenv("NNME_HEADROOM_PROBE");
    m_on = (p != nullptr && p[0] != '\0');
    if (m_on)
    {
      m_path = p;
    }
  });
  return m_on;
}

void NnmeHeadroomProbe::ensureOpen()
{
  // yvvyee: open the CSV on first use and write the header
  if (m_on && !m_csv.is_open())
  {
    m_csv.open(m_path);
    if (m_csv.is_open())
    {
      m_csv << "poc,refIdx,w,h,imvShift,costNN,costDCTIF,delta\n";
    }
  }
}

void NnmeHeadroomProbe::record(int poc, int refIdx, int w, int h, int imvShift,
                               uint64_t costNN, uint64_t costDCTIF)
{
  if (!enabled())
  {
    return;
  }

  std::lock_guard<std::mutex> lock(m_mutex);
  ensureOpen();

  // yvvyee: NN-minus-DCTIF cost delta (negative => NN wins)
  const long double delta = (long double) costNN - (long double) costDCTIF;
  m_total++;
  m_sumDelta += delta;
  m_sumNN    += (long double) costNN;
  m_sumDCTIF += (long double) costDCTIF;
  if (costNN < costDCTIF)
  {
    m_nnWin++;
  }
  else if (costNN > costDCTIF)
  {
    m_dctifWin++;
  }
  else
  {
    m_tie++;
  }

  if (m_csv.is_open())
  {
    m_csv << poc << ',' << refIdx << ',' << w << ',' << h << ',' << imvShift << ','
          << costNN << ',' << costDCTIF << ',' << (double) delta << '\n';
  }
}

NnmeHeadroomProbe::~NnmeHeadroomProbe()
{
  // yvvyee: emit the aggregate headroom summary at program exit
  if (m_total == 0)
  {
    return;
  }
  const double inv = 100.0 / (double) m_total;
  std::fprintf(stderr,
    "\n[NNME HEADROOM PROBE] blocks=%llu  NN_win=%.2f%%  DCTIF_win=%.2f%%  tie=%.2f%%"
    "  meanDelta(NN-DCTIF)=%.1f  meanCostNN=%.1f  meanCostDCTIF=%.1f\n",
    (unsigned long long) m_total,
    (double) m_nnWin * inv, (double) m_dctifWin * inv, (double) m_tie * inv,
    (double) (m_sumDelta / (long double) m_total),
    (double) (m_sumNN    / (long double) m_total),
    (double) (m_sumDCTIF / (long double) m_total));
  if (m_csv.is_open())
  {
    m_csv.close();
  }
}
