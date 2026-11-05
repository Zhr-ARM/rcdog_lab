#include "sim_controller/mujoco_sensors.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

namespace sim_controller
{
namespace
{
constexpr double kPi = 3.14159265358979323846;

int sensor_address(const mjModel * model, const std::string & name, int dimension, int type)
{
  const int id = mj_name2id(model, mjOBJ_SENSOR, name.c_str());
  if (id < 0 || model->sensor_dim[id] != dimension || model->sensor_type[id] != type) {
    throw std::runtime_error("Missing or incompatible MuJoCo sensor: " + name);
  }
  return model->sensor_adr[id];
}

double next_capture(double time, double rate)
{
  return (std::floor(time * rate + 1e-8) + 1.0) / rate;
}
}  // namespace

MujocoSensors::MujocoSensors(const mjModel * model, SensorOptions options)
: options_(std::move(options)), random_(options_.seed)
{
  if (options_.imu_rate <= 0 || options_.lidar_rate <= 0 || options_.rows <= 0 ||
    options_.columns <= 0 || options_.range_min < 0 ||
    options_.cast_range <= options_.range_min || options_.noise_std < 0 ||
    options_.correlated_block_size < 1 || options_.missing_strength < 0 ||
    options_.missing_probability_cap < 0 || options_.missing_probability_cap > 1 ||
    options_.frame_drop_probability < 0 || options_.frame_drop_probability > 1 ||
    options_.latency_range[0] < 0 || options_.latency_range[1] < options_.latency_range[0] ||
    options_.elevation_deg[0] >= options_.elevation_deg[1] ||
    options_.azimuth_deg[0] >= options_.azimuth_deg[1])
  {
    throw std::invalid_argument("Invalid sensor grid, cadence, range or augmentation configuration");
  }
  if (options_.imu_enabled) {
    orientation_address_ = sensor_address(model, options_.imu_orientation, 4, mjSENS_FRAMEQUAT);
    gyro_address_ = sensor_address(model, options_.imu_gyro, 3, mjSENS_GYRO);
    acceleration_address_ = sensor_address(model, options_.imu_accelerometer, 3, mjSENS_ACCELEROMETER);
  }
  if (!options_.lidar_enabled) {return;}
  lidar_site_ = mj_name2id(model, mjOBJ_SITE, options_.lidar_site.c_str());
  if (lidar_site_ < 0) {throw std::runtime_error("Missing lidar site: " + options_.lidar_site);}
  const int side = static_cast<int>(std::sqrt(options_.rays_per_cell));
  if (side < 1 || side * side != options_.rays_per_cell) {
    throw std::invalid_argument("rays_per_cell must be a positive square");
  }
  // 与训练端相同：行从负仰角到正仰角，列从负方位角到正方位角；
  // 每格的子射线按子格中心采样，而不是重复投射同一条中心射线。
  for (int row = 0; row < options_.rows; ++row) {
    for (int column = 0; column < options_.columns; ++column) {
      for (int vertical = 0; vertical < side; ++vertical) {
        for (int horizontal = 0; horizontal < side; ++horizontal) {
          const double azimuth = (options_.azimuth_deg[0] +
            (column + (horizontal + 0.5) / side) *
            (options_.azimuth_deg[1] - options_.azimuth_deg[0]) / options_.columns) * kPi / 180;
          const double elevation = (options_.elevation_deg[0] +
            (row + (vertical + 0.5) / side) *
            (options_.elevation_deg[1] - options_.elevation_deg[0]) / options_.rows) * kPi / 180;
          local_rays_.push_back({std::cos(elevation) * std::cos(azimuth),
            std::cos(elevation) * std::sin(azimuth), std::sin(elevation)});
          ray_cells_.push_back(row * options_.columns + column);
        }
      }
    }
  }
  world_rays_.resize(3 * local_rays_.size());
  distances_.resize(local_rays_.size());
  geom_ids_.resize(local_rays_.size());
  const auto pixels = static_cast<std::size_t>(options_.rows * options_.columns);
  missing_probability_.assign(pixels, 0.0);
  missing_persistence_.assign(pixels, 0.0);
  missing_.assign(pixels, false);
  load_spatial_profile();
}

void MujocoSensors::load_spatial_profile()
{
  if (!options_.noise_enabled || options_.spatial_profile.empty()) {return;}
  std::ifstream file(options_.spatial_profile);
  if (!file) {throw std::runtime_error("Cannot read lidar spatial profile: " + options_.spatial_profile);}
  const auto profile = nlohmann::json::parse(file);
  const auto & spec = profile.at("observation_spec");
  if (profile.at("schema_version") != 1 || spec.at("rows") != options_.rows ||
    spec.at("cols") != options_.columns ||
    spec.at("azimuth_min_deg") != options_.azimuth_deg[0] ||
    spec.at("azimuth_max_deg") != options_.azimuth_deg[1] ||
    spec.at("elevation_min_deg") != options_.elevation_deg[0] ||
    spec.at("elevation_max_deg") != options_.elevation_deg[1] ||
    spec.at("min_range_m") != options_.range_min)
  {
    throw std::runtime_error("Lidar spatial profile differs from configured angular grid");
  }
  const auto & probabilities = profile.at("empirical_empty_probability");
  const auto & persistence = profile.at("empirical_empty_persistence");
  const double source_period = profile.at("nominal_period_s");
  if (source_period <= 0 || probabilities.size() != static_cast<std::size_t>(options_.rows) ||
    persistence.size() != static_cast<std::size_t>(options_.rows))
  {
    throw std::runtime_error("Invalid lidar spatial profile dimensions or period");
  }
  for (int row = 0; row < options_.rows; ++row) {
    if (probabilities.at(row).size() != static_cast<std::size_t>(options_.columns) ||
      persistence.at(row).size() != static_cast<std::size_t>(options_.columns))
    {
      throw std::runtime_error("Invalid lidar spatial profile row length");
    }
    for (int column = 0; column < options_.columns; ++column) {
      const int pixel = row * options_.columns + column;
      const double empirical = std::clamp(probabilities.at(row).at(column).get<double>(), 0.0, 1.0);
      const double empirical_persistence = persistence.at(row).at(column);
      const double probability = std::min(
        empirical * options_.missing_strength, options_.missing_probability_cap);
      double correlation = empirical < 1 - 1e-6 ? std::clamp(
        (empirical_persistence - empirical) / std::max(1 - empirical, 1e-6), 0.0, 0.95) : 0.0;
      correlation = std::pow(correlation, 1.0 / options_.lidar_rate / source_period);
      missing_probability_[pixel] = probability;
      missing_persistence_[pixel] = probability + (1 - probability) * correlation;
    }
  }
}

RangeImageSample MujocoSensors::capture_lidar(const mjModel * model, mjData * data)
{
  const mjtNum * origin = data->site_xpos + 3 * lidar_site_;
  const mjtNum * rotation = data->site_xmat + 9 * lidar_site_;
  for (std::size_t ray = 0; ray < local_rays_.size(); ++ray) {
    mju_mulMatVec3(world_rays_.data() + 3 * ray, rotation, local_rays_[ray].data());
  }
  // 方向与起点均在世界坐标；无限 broad-phase cutoff 避免大地面因 geom 原点
  // 太远被错误剔除。随后再按每条射线实际距离应用 6 m 上限。
  // 默认只看 world group 0/3，不包含机器人 group 1/4，因此没有自身遮挡。
  mj_multiRay(model, data, origin, world_rays_.data(), options_.geom_groups.data(),
    1, -1, geom_ids_.data(), distances_.data(), nullptr, static_cast<int>(local_rays_.size()), mjMAXVAL);
  RangeImageSample image{data->time, options_.rows, options_.columns,
    std::vector<float>(options_.rows * options_.columns, std::numeric_limits<float>::infinity())};
  PointCloudSample cloud{data->time, options_.cast_range, {}};
  cloud.points.reserve(distances_.size());
  for (std::size_t ray = 0; ray < distances_.size(); ++ray) {
    const double distance = distances_[ray];
    if (distance >= options_.range_min && distance <= options_.cast_range) {
      image.ranges[ray_cells_[ray]] = std::min(image.ranges[ray_cells_[ray]], static_cast<float>(distance));
      // 复用已有射线命中，不增加扫描；原始点云仅显示，不进入策略的距离图预处理。
      cloud.points.push_back({
        {origin[0] + distance * world_rays_[3 * ray],
          origin[1] + distance * world_rays_[3 * ray + 1],
          origin[2] + distance * world_rays_[3 * ray + 2]}, static_cast<float>(distance)});
    }
  }
  {
    const std::lock_guard<std::mutex> lock(output_mutex_);
    point_cloud_ = std::move(cloud);
  }
  if (!options_.noise_enabled) {return image;}
  std::normal_distribution<double> gaussian(0.0, options_.noise_std);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const int block = options_.correlated_block_size;
  const int block_columns = (options_.columns + block - 1) / block;
  std::vector<double> uniforms(((options_.rows + block - 1) / block) * block_columns);
  for (auto & value : uniforms) {value = uniform(random_);}
  // 空像素分布只作为训练兼容的经验先验，不将办公室空像素率解释为硬件掉点率。
  // 噪声每个物理 capture 只采一次；发布/策略重复读同一帧不会重新采噪声。
  for (int row = 0; row < options_.rows; ++row) {
    for (int column = 0; column < options_.columns; ++column) {
      const int pixel = row * options_.columns + column;
      const double probability = missing_probability_[pixel];
      const double persistence = missing_persistence_[pixel];
      const double enter = probability * (1 - persistence) / std::max(1 - probability, 1e-6);
      missing_[pixel] = probability >= 1.0 ||
        uniforms[(row / block) * block_columns + column / block] < (missing_[pixel] ? persistence : enter);
      const double distance = image.ranges[pixel] + gaussian(random_);
      image.ranges[pixel] = !missing_[pixel] && distance >= options_.range_min ?
        static_cast<float>(distance) : std::numeric_limits<float>::infinity();
    }
  }
  return image;
}

void MujocoSensors::sample(const mjModel * model, mjData * data)
{
  SensorBatch batch;
  if (options_.imu_enabled && data->time + 1e-10 >= next_imu_) {
    ImuSample imu;
    imu.capture_time = data->time;
    std::copy_n(data->sensordata + orientation_address_, 4, imu.orientation_wxyz.begin());
    // site gyro 直接给出 imu/base_link 轴向角速度，不误用惯性主轴 frame 的 body velocity。
    std::copy_n(data->sensordata + gyro_address_, 3, imu.angular_velocity.begin());
    std::copy_n(data->sensordata + acceleration_address_, 3, imu.linear_acceleration.begin());
    batch.imu.push_back(imu);
    next_imu_ = next_capture(data->time, options_.imu_rate);
  }
  if (options_.lidar_enabled && data->time + 1e-10 >= next_lidar_) {
    auto image = capture_lidar(model, data);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    if (!options_.noise_enabled || uniform(random_) >= options_.frame_drop_probability) {
      const double latency = options_.noise_enabled ? options_.latency_range[0] +
        uniform(random_) * (options_.latency_range[1] - options_.latency_range[0]) : 0.0;
      delivery_queue_.push_back({data->time + latency, std::move(image)});
    }
    next_lidar_ = next_capture(data->time, options_.lidar_rate);
  }
  for (auto iterator = delivery_queue_.begin(); iterator != delivery_queue_.end();) {
    if (iterator->release_time > data->time + 1e-10) {++iterator; continue;}
    // 延迟乱序时不能让迟到的旧帧覆盖已经交付的新帧；header 始终保留 capture time。
    if (iterator->image.capture_time > last_delivery_capture_) {
      last_delivery_capture_ = iterator->image.capture_time;
      batch.lidar.push_back(std::move(iterator->image));
    }
    iterator = delivery_queue_.erase(iterator);
  }
  if (!batch.imu.empty() || !batch.lidar.empty()) {
    const std::lock_guard<std::mutex> lock(output_mutex_);
    for (auto & imu : batch.imu) {output_.imu.push_back(std::move(imu));}
    for (auto & image : batch.lidar) {output_.lidar.push_back(std::move(image));}
  }
}

SensorBatch MujocoSensors::take_samples()
{
  const std::lock_guard<std::mutex> lock(output_mutex_);
  SensorBatch result;
  result.imu.swap(output_.imu);
  result.lidar.swap(output_.lidar);
  return result;
}

PointCloudSample MujocoSensors::point_cloud()
{
  const std::lock_guard<std::mutex> lock(output_mutex_);
  return point_cloud_;
}

}  // namespace sim_controller
