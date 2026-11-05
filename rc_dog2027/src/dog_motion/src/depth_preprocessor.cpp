#include "dog_motion/depth_preprocessor.hpp"
#include <algorithm>
namespace dog_motion
{
void DepthPreprocessor::reset()
{
  for (auto & frame : frames_) {frame.fill(1.0F);} stack_.fill(1.0F);
}
const DepthStack & DepthPreprocessor::update(const DepthFrame & raw)
{
  frames_[0] = frames_[1]; frames_[1] = frames_[2];
  for (std::size_t p = 0; p < kDepthPixels; ++p) {
    // 正无穷表示无回波；小于最小量程或达到 2 m 均编码为训练端的 1。
    frames_[2][p] = raw[p] >= 0.2F && raw[p] < 2.0F ? raw[p] / 2.0F : 1.0F;
  }
  // 10 Hz 更新三槽，取最老两帧，跳过最新槽；允许读取重复的实际扫描帧。
  std::copy(frames_[0].begin(), frames_[0].end(), stack_.begin());
  std::copy(frames_[1].begin(), frames_[1].end(), stack_.begin() + kDepthPixels);
  return stack_;
}
}
