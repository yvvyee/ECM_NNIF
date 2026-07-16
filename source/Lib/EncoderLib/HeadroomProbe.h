#pragma once

#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>

// yvvyee: Headroom probe for the NN fractional-interpolation study.
// yvvyee: For each fractional-pel ME block, it records the motion-estimation
// yvvyee: stage cost (SATD + MV cost) computed with the NN interpolation and
// yvvyee: with the standard DCTIF, on the SAME block and integer MV. This
// yvvyee: measures — without any training — whether the NN filter ever beats
// yvvyee: DCTIF at the ME stage, i.e. whether interpolation headroom exists.
// yvvyee: Gated at runtime by the env var NNME_HEADROOM_PROBE (value = CSV path).
class NnmeHeadroomProbe
{
public:
  // yvvyee: returns true when the probe is enabled (env var set to a path)
  bool enabled();

  // yvvyee: record one fractional-ME block comparison
  void record(int poc, int refIdx, int w, int h, int imvShift,
              uint64_t costNN, uint64_t costDCTIF);

  // yvvyee: prints the aggregate summary at program exit
  ~NnmeHeadroomProbe();

private:
  // yvvyee: open the CSV lazily on first record
  void ensureOpen();

  std::mutex     m_mutex;
  std::ofstream  m_csv;
  std::once_flag m_onceFlag;      // yvvyee: env var resolved exactly once (thread-safe)
  bool           m_on = false;    // yvvyee: probe active flag
  std::string    m_path;

  // yvvyee: aggregate counters over all recorded fractional blocks
  uint64_t   m_total     = 0;
  uint64_t   m_nnWin     = 0;     // yvvyee: NN cost strictly below DCTIF
  uint64_t   m_dctifWin  = 0;     // yvvyee: DCTIF cost strictly below NN
  uint64_t   m_tie       = 0;
  long double m_sumDelta = 0.0L;  // yvvyee: sum of (costNN - costDCTIF)
  long double m_sumNN    = 0.0L;
  long double m_sumDCTIF = 0.0L;
};

// yvvyee: single global probe instance; its destructor emits the summary
extern NnmeHeadroomProbe g_nnmeHeadroom;
