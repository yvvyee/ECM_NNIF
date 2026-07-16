#include "TrainDump.h"
#include <cstdio>
#include <stdexcept>

void TrainDump::open(const std::string& path)
{
  m_count = 0;
  m_file.open(path, std::ios::binary | std::ios::trunc);
  if (!m_file)
    throw std::runtime_error("TrainDump: cannot open " + path);
  fprintf(stderr, "[TrainDump] opened: %s\n", path.c_str());
}

void TrainDump::write(const TrainRecord& rec)
{
  std::lock_guard<std::mutex> lock(m_mutex);
  m_file.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
  ++m_count;
}

void TrainDump::close()
{
  std::lock_guard<std::mutex> lock(m_mutex);
  if (m_file.is_open())
  {
    m_file.close();
    fprintf(stderr, "[TrainDump] closed: %lld records written\n", (long long)m_count);
  }
}
