#pragma once
#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>

// Per-block metadata record for NSIF training data collection.
// Written once per fractional-pel luma MC block during encoding.
#pragma pack(push, 1)
struct TrainRecord {
  int32_t poc;       // current frame POC
  int32_t ref_poc;   // reference frame POC
  int16_t x;         // luma block top-left x
  int16_t y;         // luma block top-left y
  uint8_t w;         // luma block width
  uint8_t h;         // luma block height
  int16_t mv_x;      // integer MV x (luma samples)
  int16_t mv_y;      // integer MV y (luma samples)
  uint8_t xFrac;     // horizontal fractional phase 0-15
  uint8_t yFrac;     // vertical fractional phase 0-15
  int8_t  qp;        // slice QP
  uint8_t ref_list;  // 0=L0, 1=L1
};
#pragma pack(pop)
static_assert(sizeof(TrainRecord) == 22, "TrainRecord layout changed");

class TrainDump {
public:
  void open(const std::string& path);
  void write(const TrainRecord& rec);
  void close();
  bool isOpen() const { return m_file.is_open(); }
  int64_t getCount() const { return m_count; }

private:
  std::ofstream m_file;
  std::mutex    m_mutex;
  int64_t       m_count = 0;
};
