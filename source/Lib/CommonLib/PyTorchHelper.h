// PyTorchHelper.h - libtorch inference wrapper for NN-based fractional-pel ME
// Original: yw.lee 2022, ported to ECM 2026

#ifndef ECM_PYTORCHHELPER_H
#define ECM_PYTORCHHELPER_H

#ifdef USE_NN_ME

#include <mutex>
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

// libtorch's C10 headers redefine CHECK as a 1-arg macro, which conflicts
// with ECM's 2-arg CHECK. Save/restore around the torch includes.
#pragma push_macro("CHECK")
#undef CHECK
#include <torch/torch.h>
#include <torch/script.h>
#pragma pop_macro("CHECK")

class PyTorchHelper
{
private:
  torch::jit::script::Module m_model;
  torch::Device              m_device = torch::kCPU;
  bool                       m_loaded = false;
  mutable std::mutex         m_mutex;  // guards m_model.forward() for multi-threaded ME

public:
  PyTorchHelper(const std::string& modelPath, int deviceNo);
  bool isLoaded() const { return m_loaded; }

  // Returns 15 sub-pel positions (rows x cols, float normalised 0-1)
  // Output index layout matches 4x-upsampled grid: [fracY][fracX] excluding (0,0)
  std::vector<cv::Mat> predictFractionalPels(const float* buf, int height, int width);

  // Same as above but also takes a QP map as second channel input
  std::vector<cv::Mat> predictFractionalPelsWithQMap(const float* buf, const float* qmap,
                                                     int height, int width);
};

#endif // USE_NN_ME

#endif // ECM_PYTORCHHELPER_H
