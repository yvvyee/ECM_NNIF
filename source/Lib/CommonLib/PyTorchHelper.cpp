// PyTorchHelper.cpp - libtorch inference for NN-based fractional-pel ME
// Original: yw.lee 2022, ported to ECM 2026

#define OPENCV_TRAITS_ENABLE_DEPRECATED
#include "PyTorchHelper.h"

#ifdef USE_NN_ME

static std::vector<cv::Mat> tensorToMats(torch::Tensor& output)
{
  // Use ACTUAL output spatial size — model may produce smaller output than input
  // (valid-padding convolutions). Using input size here would read past the tensor.
  const int outH    = static_cast<int>(output.sizes()[1]);
  const int outW    = static_cast<int>(output.sizes()[2]);
  const int imgSize = outH * outW;
  const int nPreds  = static_cast<int>(output.sizes()[3]);
  std::vector<cv::Mat> preds;
  preds.reserve(nPreds);
  for (int i = 0; i < nPreds; i++)
  {
    cv::Mat m(outH, outW, CV_32FC1);
    std::memcpy(m.data, output.data_ptr<float>() + imgSize * i, sizeof(float) * imgSize);
    preds.push_back(m);
  }
  return preds;
}

PyTorchHelper::PyTorchHelper(const std::string& modelPath, int deviceNo)
{
  cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_FATAL);
  try
  {
    if (deviceNo >= 0 && torch::cuda::is_available())
    {
      m_device = torch::Device("cuda:" + std::to_string(deviceNo));
      std::cerr << "[PyTorchHelper] Using CUDA device " << deviceNo << "\n";
    }
    else
    {
      std::cerr << "[PyTorchHelper] Using CPU\n";
    }
    std::ifstream ifs(modelPath, std::ifstream::binary);
    if (!ifs.good())
    {
      std::cerr << "[PyTorchHelper] Cannot open model file: " << modelPath << "\n";
      return;
    }
    m_model  = torch::jit::load(ifs, m_device);
    m_model.eval();
    m_loaded = true;
    std::cerr << "[PyTorchHelper] Loaded: " << modelPath << "\n";
  }
  catch (const c10::Error& e)
  {
    std::cerr << "[PyTorchHelper] c10::Error loading model " << modelPath << ": " << e.what() << "\n";
  }
  catch (const std::exception& e)
  {
    std::cerr << "[PyTorchHelper] std::exception loading model " << modelPath << ": " << e.what() << "\n";
  }
}

std::vector<cv::Mat> PyTorchHelper::predictFractionalPels(const float* buf, int height, int width)
{
  if (!m_loaded) { return {}; }
  std::lock_guard<std::mutex> lock(m_mutex);
  c10::InferenceMode guard;
  torch::Tensor imgTensor =
    torch::from_blob(const_cast<float*>(buf), {1, 1, height, width}, torch::kFloat)
      .to(m_device);

  try
  {
    torch::Tensor output = m_model.forward({imgTensor}).toTensor();
    output = output.permute({0, 2, 3, 1}).contiguous().cpu().detach();
    return tensorToMats(output);
  }
  catch (const c10::Error& e)
  {
    std::cerr << "[PyTorchHelper] forward c10::Error: " << e.what_without_backtrace() << "\n";
    return {};
  }
  catch (const std::exception& e)
  {
    std::cerr << "[PyTorchHelper] forward exception: " << e.what() << "\n";
    return {};
  }
}

std::vector<cv::Mat> PyTorchHelper::predictFractionalPelsWithQMap(const float* buf,
                                                                   const float* qmap,
                                                                   int height, int width)
{
  if (!m_loaded) { return {}; }
  std::lock_guard<std::mutex> lock(m_mutex);
  c10::InferenceMode guard;  // thread-local; must be per-call, not a class member
  torch::Tensor frameTensor =
    torch::from_blob(const_cast<float*>(buf),  {1, 1, height, width}, torch::kFloat).to(m_device);
  torch::Tensor qmapTensor  =
    torch::from_blob(const_cast<float*>(qmap), {1, 1, height, width}, torch::kFloat).to(m_device);
  torch::Tensor inputTensor = torch::cat({frameTensor, qmapTensor}, 1);

  try
  {
    torch::Tensor output = m_model.forward({inputTensor}).toTensor();
    output = output.permute({0, 2, 3, 1}).contiguous().cpu().detach();
    return tensorToMats(output);
  }
  catch (const c10::Error& e)
  {
    std::cerr << "[PyTorchHelper] forward c10::Error: " << e.what_without_backtrace() << "\n";
    return {};
  }
  catch (const std::exception& e)
  {
    std::cerr << "[PyTorchHelper] forward exception: " << e.what() << "\n";
    return {};
  }
}

#endif // USE_NN_ME
