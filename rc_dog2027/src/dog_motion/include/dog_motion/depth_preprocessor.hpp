#pragma once
#include "dog_motion/motion_types.hpp"
namespace dog_motion
{
class DepthPreprocessor
{
public:
  DepthPreprocessor() {reset();}
  void reset();
  const DepthStack & update(const DepthFrame & raw_meters);
  const DepthStack & stack() const {return stack_;}
private:
  std::array<DepthFrame, 3> frames_{};
  DepthStack stack_{};
};
}
