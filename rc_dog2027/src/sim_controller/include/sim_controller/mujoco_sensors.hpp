#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

namespace sim_controller
{

struct SensorOptions
{
  bool imu_enabled{true};
  bool lidar_enabled{true};
  double imu_rate{100.0};
  double lidar_rate{15.0};
  std::string imu_orientation{"imu_orientation"};
  std::string imu_gyro{"imu_gyro"};
  std::string imu_accelerometer{"imu_accelerometer"};
  std::string lidar_site{"odin1"};
  int rows{25};
  int columns{60};
  int rays_per_cell{4};
  std::array<double, 2> elevation_deg{-45.0, 45.0};
  std::array<double, 2> azimuth_deg{-60.0, 60.0};
  double range_min{0.2};
  double cast_range{6.0};
  std::array<mjtByte, mjNGROUP> geom_groups{1, 0, 0, 1, 0, 0};
  bool noise_enabled{true};
  double noise_std{0.005};
  std::string spatial_profile;
  double missing_strength{0.25};
  double missing_probability_cap{0.05};
  int correlated_block_size{2};
  double frame_drop_probability{0.0};
  std::array<double, 2> latency_range{0.0, 0.0};
  unsigned seed{0};
};

struct ImuSample
{
  double capture_time{};
  std::array<double, 4> orientation_wxyz{};
  std::array<double, 3> angular_velocity{};
  std::array<double, 3> linear_acceleration{};
};

struct RangeImageSample
{
  double capture_time{};
  int rows{};
  int columns{};
  std::vector<float> ranges;
};

// 显示点保留采样瞬间的世界坐标；不能用下一帧机身位姿重建旧扫描。
struct CloudPoint
{
  std::array<mjtNum, 3> world;
  float distance;
};

struct PointCloudSample
{
  double capture_time{-1.0};
  double range_max{6.0};
  std::vector<CloudPoint> points;
};

struct SensorBatch
{
  std::vector<ImuSample> imu;
  std::vector<RangeImageSample> lidar;
};

// 只读取调用者持锁的唯一物理世界；ROS 转换与发布放在锁外。
class MujocoSensors
{
public:
  MujocoSensors(const mjModel * model, SensorOptions options = {});
  void sample(const mjModel * model, mjData * data);
  SensorBatch take_samples();
  PointCloudSample point_cloud();

private:
  struct Delivery {double release_time; RangeImageSample image;};
  void load_spatial_profile();
  RangeImageSample capture_lidar(const mjModel * model, mjData * data);
  SensorOptions options_;
  int orientation_address_{-1};
  int gyro_address_{-1};
  int acceleration_address_{-1};
  int lidar_site_{-1};
  double next_imu_{0.0};
  double next_lidar_{0.0};
  double last_delivery_capture_{-1.0};
  std::vector<std::array<mjtNum, 3>> local_rays_;
  std::vector<mjtNum> world_rays_;
  std::vector<mjtNum> distances_;
  std::vector<int> geom_ids_;
  std::vector<int> ray_cells_;
  std::vector<double> missing_probability_;
  std::vector<double> missing_persistence_;
  std::vector<bool> missing_;
  std::mt19937 random_;
  std::deque<Delivery> delivery_queue_;
  std::mutex output_mutex_;
  SensorBatch output_;
  PointCloudSample point_cloud_;
};

}  // namespace sim_controller
