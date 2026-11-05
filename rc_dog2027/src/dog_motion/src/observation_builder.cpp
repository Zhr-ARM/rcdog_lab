#include "dog_motion/observation_builder.hpp"
#include <algorithm>
namespace dog_motion
{
void ObservationBuilder::reset() {history_.fill(0.0F);}
const History & ObservationBuilder::update(const JointFeedback & joints, const BodyState & body,
  const VelocityCommand & command, const Actions & previous)
{
  // 每 20 ms 只插入一帧，最新帧在前；不能用同一次反馈填满十帧。
  std::move_backward(history_.begin(), history_.end() - kObservationSize, history_.end());
  for (std::size_t i = 0; i < 3; ++i) {history_[i] = body.angular_velocity[i] * 0.25;}
  const auto & q = body.orientation_xyzw;
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  // orientation 是机身到世界的旋转，重力投影为 R_WB^T * [0,0,-1]。
  history_[3] = -2.0 * (x * z - w * y);
  history_[4] = -2.0 * (y * z + w * x);
  history_[5] = -(1.0 - 2.0 * (x * x + y * y));
  history_[6] = command[0] * 2.0; history_[7] = command[1] * 2.0;
  history_[8] = command[2] * 0.25;
  for (std::size_t n = 0; n < kJointCount; ++n) {
    const auto r = kNetworkToRos[n];
    history_[9 + n] = joints.position[r] - defaults_[r];
    history_[21 + n] = joints.velocity[r] * 0.05;
    // 必须保存网络原始 action，不能用经过限幅的位置目标替代。
    history_[33 + n] = previous[n] * 0.1;
  }
  return history_;
}
}
