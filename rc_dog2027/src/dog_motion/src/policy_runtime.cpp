#include "dog_motion/policy_runtime.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include <openssl/evp.h>
#include <yaml-cpp/yaml.h>
namespace dog_motion
{
namespace
{
std::string sha256(const std::filesystem::path & path)
{
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {throw std::runtime_error("无法读取模型文件: " + path.string() +
    "；请从项目 Release 下载 v0.3_16500 ONNX 模型包，解压到 dog_motion/models/，详见 models/README.md");}
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
    throw std::runtime_error("无法初始化 SHA-256");
  }
  std::array<char, 65536> buffer{};
  while (stream) {
    stream.read(buffer.data(), buffer.size());
    if (EVP_DigestUpdate(ctx.get(), buffer.data(), stream.gcount()) != 1) {
      throw std::runtime_error("模型 SHA-256 计算失败");
    }
  }
  if (!stream.eof()) {throw std::runtime_error("读取模型失败: " + path.string());}
  std::array<unsigned char, EVP_MAX_MD_SIZE> hash{}; unsigned int size = 0;
  if (EVP_DigestFinal_ex(ctx.get(), hash.data(), &size) != 1) {
    throw std::runtime_error("模型 SHA-256 结束失败");
  }
  std::ostringstream out;
  for (unsigned int i = 0; i < size; ++i) {
    out << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(hash[i]);
  }
  return out.str();
}
Joints per_leg(const YAML::Node & node, const std::string & key)
{
  const auto values = node[key].as<std::vector<double>>();
  if (values.size() != kJointCount) {throw std::runtime_error("manifest control." + key + " 应有12项");}
  Joints result{};
  for (std::size_t n = 0; n < kJointCount; ++n) {result[kNetworkToRos[n]] = values[n];}
  return result;
}
void check_interface(Ort::Session & session, bool input, const std::vector<std::string> & names,
  const std::vector<std::vector<int64_t>> & shapes)
{
  if ((input ? session.GetInputCount() : session.GetOutputCount()) != names.size()) {
    throw std::runtime_error("ONNX 输入或输出数量与固定策略契约不一致");
  }
  Ort::AllocatorWithDefaultOptions alloc;
  for (std::size_t i = 0; i < names.size(); ++i) {
    const auto name = input ? session.GetInputNameAllocated(i, alloc) :
      session.GetOutputNameAllocated(i, alloc);
    const auto type = input ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
    const auto tensor = type.GetTensorTypeAndShapeInfo();
    const auto actual_shape = tensor.GetShape();
    if (names[i] != name.get() || tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      actual_shape != shapes[i])
    {
      throw std::runtime_error("ONNX 张量名称、类型或维度不匹配: " + names[i]);
    }
  }
}
}
struct PolicyRuntime::Impl
{
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "dog_motion"};
  Ort::SessionOptions options;
  Ort::MemoryInfo memory{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
  std::unique_ptr<Ort::Session> policy, sensor;
  std::array<float, 512> hidden{}, feature{};
  PolicyContract contract;
  Impl(const std::string & directory, int threads)
  {
    if (threads < 1) {throw std::invalid_argument("inference_threads 应为正整数");}
    const auto root = std::filesystem::absolute(directory);
    const auto manifest = YAML::LoadFile((root / "manifest.yaml").string());
    if (manifest["schema_version"].as<int>() != 1) {
      throw std::runtime_error("不支持此模型 manifest schema_version");
    }
    contract.release_id = manifest["release_id"].as<std::string>();
    // C++ 观测和缓存实现有固定时间/排列语义，拒绝外观相同而语义不同的发布配置。
    const auto obs = manifest["observations"], sensor_config = manifest["sensor"];
    if (obs["proprio_dim"].as<int>() != 45 || obs["history_length"].as<int>() != 10 ||
      obs["history_dim"].as<int>() != 450 || obs["history_order"].as<std::string>() != "newest_first" ||
      obs["empirical_normalization"].as<bool>() || obs["reset_history_value"].as<double>() != 0.0 ||
      obs["reset_previous_action_value"].as<double>() != 0.0)
    {throw std::runtime_error("manifest 本体观测契约与当前实现不兼容");}
    const std::vector<std::string> field_names{"angular_velocity", "projected_gravity", "linear_command_xy",
      "angular_command_z", "joint_position_minus_default", "joint_velocity", "previous_raw_action"};
    const std::array<int, 7> offsets{0,3,6,8,9,21,33}, sizes{3,3,2,1,12,12,12};
    const std::array<double, 7> scales{.25,1.0,2.0,.25,1.0,.05,.1};
    if (obs["fields"].size() != field_names.size()) {throw std::runtime_error("观测字段数量不匹配");}
    for (std::size_t i = 0; i < field_names.size(); ++i) {
      const auto f = obs["fields"][i];
      if (f["name"].as<std::string>() != field_names[i] || f["offset"].as<int>() != offsets[i] ||
        f["size"].as<int>() != sizes[i] || f["scale"].as<double>() != scales[i])
      {throw std::runtime_error("manifest 观测字段不匹配: " + field_names[i]);}
    }
    if (sensor_config["rows"].as<int>() != 25 || sensor_config["cols"].as<int>() != 60 ||
      sensor_config["depth_stack"].as<int>() != 2 || sensor_config["depth_delay_steps"].as<int>() != 1 ||
      sensor_config["depth_update_policy_steps"].as<int>() != 5 ||
      sensor_config["depth_buffer_length"].as<int>() != 3 ||
      sensor_config["network_depth_buffer_indices"].as<std::vector<int>>() != std::vector<int>{0,1} ||
      sensor_config["min_range_m"].as<double>() != .2 ||
      sensor_config["policy_max_range_m"].as<double>() != 2.0 ||
      sensor_config["reset_depth_value"].as<double>() != 1.0 ||
      sensor_config["reset_hidden_value"].as<double>() != 0.0 ||
      sensor_config["reset_feature_value"].as<double>() != 0.0)
    {throw std::runtime_error("manifest 感知输入/历史契约与当前实现不兼容");}
    const auto control = manifest["control"];
    if (control["policy_period_s"].as<double>() != .02 ||
      control["estimator_update_policy_steps"].as<int>() != 5 || !control["raw_action_clip"].IsNull())
    {throw std::runtime_error("manifest 推理频率或原始动作约定不兼容");}
    const auto names = control["joint_names"].as<std::vector<std::string>>();
    if (names.size() != kJointCount) {throw std::runtime_error("manifest 关节数量错误");}
    for (std::size_t n = 0; n < kJointCount; ++n) {
      if (names[n] != kJointNames[kNetworkToRos[n]]) {
        throw std::runtime_error("manifest 训练关节顺序与部署映射不一致");
      }
    }
    contract.defaults = per_leg(control, "default_joint_positions");
    contract.p = per_leg(control, "kp"); contract.d = per_leg(control, "kd");
    contract.hard_lower = per_leg(control, "hard_lower");
    contract.hard_upper = per_leg(control, "hard_upper");
    contract.target_rates = per_leg(control, "joint_target_velocity_limits");
    contract.action_scale = control["action_scale"].as<double>();
    const auto hip_scale = control["hip_action_scale"];
    contract.hip_action_scale = hip_scale && !hip_scale.IsNull() ?
      hip_scale.as<double>() : contract.action_scale;
    contract.joint_limit_factor = control["joint_target_limit_factor"].as<double>();
    const auto clip = control["action_target_clip"].as<std::vector<double>>();
    if (clip.size() != 2) {throw std::runtime_error("action_target_clip 应为两项");}
    std::copy(clip.begin(), clip.end(), contract.absolute_clip.begin());
    auto artifact_path = [&](const std::string & key) {
        const auto item = manifest["artifacts"][key];
        const auto path = root / item["path"].as<std::string>();
        if (sha256(path) != item["sha256"].as<std::string>()) {
          throw std::runtime_error("模型 hash 与 manifest 不一致: " + path.string());
        }
        return path;
      };
    // 先验证同一发布版本的两个文件，再建立会话；运行中不追踪远端 latest。
    const auto policy_path = artifact_path("policy"), sensor_path = artifact_path("sensor_estimator");
    options.SetIntraOpNumThreads(threads); options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    policy = std::make_unique<Ort::Session>(env, policy_path.c_str(), options);
    sensor = std::make_unique<Ort::Session>(env, sensor_path.c_str(), options);
    check_interface(*policy, true, {"proprio_hist", "high_feat"}, {{1,450},{1,512}});
    check_interface(*policy, false, {"actions"}, {{1,12}});
    check_interface(*sensor, true, {"prop_hist", "depth_stack", "hidden_in"},
      {{1,450},{1,2,25,60},{1,512}});
    check_interface(*sensor, false, {"feature","hidden_out","depth_latent","prop_hist_latent"},
      {{1,512},{1,512},{1,64},{1,32}});
  }
  template<std::size_t N>
  Ort::Value tensor(const std::array<float, N> & data, const std::vector<int64_t> & shape)
  {
    // ORT 的输入 API 接受可写指针，但 Run 不修改这些输入数组。
    return Ort::Value::CreateTensor<float>(memory, const_cast<float *>(data.data()), N,
      shape.data(), shape.size());
  }
};
PolicyRuntime::PolicyRuntime(const std::string & directory, int threads)
: impl_(std::make_unique<Impl>(directory, threads)) {}
PolicyRuntime::~PolicyRuntime() = default;
const PolicyContract & PolicyRuntime::contract() const {return impl_->contract;}
void PolicyRuntime::reset() {impl_->hidden.fill(0); impl_->feature.fill(0);}
void PolicyRuntime::estimate(const History & history, const DepthStack & depth)
{
  std::array<Ort::Value, 3> inputs{impl_->tensor(history, {1,450}),
    impl_->tensor(depth, {1,2,25,60}), impl_->tensor(impl_->hidden, {1,512})};
  const char * names[]{"prop_hist", "depth_stack", "hidden_in"};
  const char * outputs[]{"feature", "hidden_out"};
  auto result = impl_->sensor->Run(Ort::RunOptions{nullptr}, names, inputs.data(), 3, outputs, 2);
  std::copy_n(result[0].GetTensorData<float>(), 512, impl_->feature.begin());
  std::copy_n(result[1].GetTensorData<float>(), 512, impl_->hidden.begin());
}
Actions PolicyRuntime::act(const History & history)
{
  std::array<Ort::Value, 2> inputs{impl_->tensor(history, {1,450}),
    impl_->tensor(impl_->feature, {1,512})};
  const char * names[]{"proprio_hist", "high_feat"}; const char * outputs[]{"actions"};
  auto result = impl_->policy->Run(Ort::RunOptions{nullptr}, names, inputs.data(), 2, outputs, 1);
  Actions actions{}; std::copy_n(result[0].GetTensorData<float>(), 12, actions.begin());
  return actions;
}
}
