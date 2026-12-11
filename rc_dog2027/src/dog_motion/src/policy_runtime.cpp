#include "dog_motion/policy_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <onnxruntime_cxx_api.h>
#include <openssl/evp.h>
#include <yaml-cpp/yaml.h>

namespace dog_motion
{
namespace
{

bool ends_with(const std::string & s, const std::string & suffix) noexcept
{
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string compute_sha256(const std::filesystem::path & path)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) {throw std::runtime_error("Cannot open model file: " + path.string());}
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
    throw std::runtime_error("EVP_sha256 init failed");
  }
  std::array<char, 65536> buf{};
  while (in) {
    in.read(buf.data(), buf.size());
    EVP_DigestUpdate(ctx.get(), buf.data(), static_cast<std::size_t>(in.gcount()));
  }
  std::array<unsigned char, EVP_MAX_MD_SIZE> hash{};
  unsigned int len = 0U;
  EVP_DigestFinal_ex(ctx.get(), hash.data(), &len);
  std::ostringstream os;
  for (unsigned int i = 0U; i < len; ++i) {
    os << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(hash[i]);
  }
  return os.str();
}

enum class JsonSchema {ControlJson, PolicyConfigJson};

struct ResolvedPaths
{
  std::filesystem::path onnx;
  std::filesystem::path json;
  JsonSchema schema;
};

ResolvedPaths resolve_paths(const std::string & input)
{
  const auto p = std::filesystem::absolute(input);
  constexpr const char * kCtrl = ".onnx.control.json";
  if (std::filesystem::is_regular_file(p)) {
    const auto fn = p.filename().string();
    if (ends_with(fn, kCtrl)) {
      return {p.parent_path() / fn.substr(0, fn.size() - std::string(".control.json").size()),
              p, JsonSchema::ControlJson};
    }
    if (fn == "policy_config.json") {
      return {p.parent_path() / "policy.onnx", p, JsonSchema::PolicyConfigJson};
    }
    if (ends_with(fn, ".onnx")) {
      const auto ctrl = std::filesystem::path(p.string() + ".control.json");
      if (std::filesystem::is_regular_file(ctrl)) {return {p, ctrl, JsonSchema::ControlJson};}
      const auto pcfg = p.parent_path() / "policy_config.json";
      if (std::filesystem::is_regular_file(pcfg)) {return {p, pcfg, JsonSchema::PolicyConfigJson};}
    }
    throw std::runtime_error("Unsupported model path: " + p.string());
  }
  if (!std::filesystem::is_directory(p)) {
    throw std::runtime_error("Model directory not found: " + p.string());
  }
  std::vector<std::filesystem::path> ctrls;
  for (const auto & e : std::filesystem::directory_iterator(p)) {
    if (e.is_regular_file() && ends_with(e.path().filename().string(), kCtrl)) {
      ctrls.push_back(e.path());
    }
  }
  if (ctrls.size() == 1U) {
    const auto fn = ctrls[0].filename().string();
    return {p / fn.substr(0, fn.size() - std::string(".control.json").size()),
            ctrls[0], JsonSchema::ControlJson};
  }
  if (ctrls.size() > 1U) {
    throw std::runtime_error("Multiple *.onnx.control.json in " + p.string());
  }
  const auto pcfg = p / "policy_config.json";
  if (std::filesystem::is_regular_file(pcfg)) {
    return {p / "policy.onnx", pcfg, JsonSchema::PolicyConfigJson};
  }
  throw std::runtime_error("No policy_config.json or *.onnx.control.json in " + p.string());
}

std::array<std::size_t, kJointCount> build_joint_map(const std::vector<std::string> & names)
{
  if (names.size() != kJointCount) {throw std::runtime_error("joint_order must have 12 names");}
  std::array<std::size_t, kJointCount> map{};
  std::array<bool, kJointCount> seen{};
  for (std::size_t p = 0U; p < kJointCount; ++p) {
    const int r = dog_hw::find_joint_index(names[p]);
    if (r < 0 || seen[static_cast<std::size_t>(r)]) {
      throw std::runtime_error("Invalid or duplicate joint in JSON: " + names[p]);
    }
    seen[static_cast<std::size_t>(r)] = true;
    map[p] = static_cast<std::size_t>(r);
  }
  return map;
}

Joints read_joints12(
  const YAML::Node & node, const char * key,
  const std::array<std::size_t, kJointCount> & p2r)
{
  const auto n = node[key];
  if (!n) {throw std::runtime_error(std::string("Missing 12-joint field: ") + key);}
  Joints out{};
  if (n.IsScalar()) {out.fill(n.as<double>()); return out;}
  const auto vals = n.as<std::vector<double>>();
  if (vals.size() != kJointCount) {
    throw std::runtime_error(std::string("Field must have 12 items: ") + key);
  }
  for (std::size_t p = 0U; p < kJointCount; ++p) {out[p2r[p]] = vals[p];}
  return out;
}

ObservationTermKind parse_term_kind(const std::string & name, std::size_t & expected_dim)
{
  if (name == "velocity_command" || name == "commands") {
    expected_dim = 3U; return ObservationTermKind::VelocityCommand;
  }
  if (name == "body_angular_velocity" || name == "base_ang_vel") {
    expected_dim = 3U; return ObservationTermKind::BodyAngularVelocity;
  }
  if (name == "projected_gravity_body" || name == "projected_gravity") {
    expected_dim = 3U; return ObservationTermKind::ProjectedGravityBody;
  }
  if (name == "joint_position_minus_default" || name == "dof_pos_rel") {
    expected_dim = kJointCount; return ObservationTermKind::JointPositionMinusDefault;
  }
  if (name == "joint_velocity" || name == "dof_vel") {
    expected_dim = kJointCount; return ObservationTermKind::JointVelocity;
  }
  if (name == "previous_clipped_action" || name == "last_actions") {
    expected_dim = kJointCount; return ObservationTermKind::PreviousClippedAction;
  }
  throw std::runtime_error("Unsupported observation term: " + name);
}

std::array<double, kJointCount> parse_scale_arr(const YAML::Node & n, std::size_t dim)
{
  std::array<double, kJointCount> out{};
  out.fill(1.0);
  if (!n) {return out;}
  if (n.IsScalar()) {out.fill(n.as<double>()); return out;}
  const auto v = n.as<std::vector<double>>();
  if (v.size() == 1U) {out.fill(v[0]); return out;}
  if (v.size() != dim) {throw std::runtime_error("Observation term scale length mismatch");}
  for (std::size_t i = 0U; i < dim; ++i) {out[i] = v[i];}
  return out;
}

void parse_history_flags(
  const std::string & order, const std::string & pad, PolicyContract & c)
{
  if (order == "newest_first") {c.history_newest_first = true;}
  else if (order == "oldest_first") {c.history_newest_first = false;}
  else {throw std::runtime_error("Unsupported history order: " + order);}

  if (pad == "repeat_first") {c.history_repeat_first = true;}
  else if (pad == "zeros") {c.history_repeat_first = false;}
  else {throw std::runtime_error("Unsupported history init/padding: " + pad);}
}

void read_limits12(
  const YAML::Node & limits, const std::array<std::size_t, kJointCount> & p2r, PolicyContract & c)
{
  if (!limits || !limits.IsSequence() || limits.size() != kJointCount) {
    throw std::runtime_error("Invalid 12-joint position limits in JSON");
  }
  for (std::size_t p = 0U; p < kJointCount; ++p) {
    const auto pair = limits[p].as<std::vector<double>>();
    if (pair.size() != 2U || pair[0] >= pair[1]) {throw std::runtime_error("Invalid joint limit pair");}
    c.hard_lower[p2r[p]] = pair[0];
    c.hard_upper[p2r[p]] = pair[1];
  }
}

void load_control_json(
  const YAML::Node & root, const std::filesystem::path & onnx_path, PolicyContract & c)
{
  if (compute_sha256(onnx_path) != root["policy_sha256"].as<std::string>()) {
    throw std::runtime_error("ONNX SHA-256 mismatch with control.json: " + onnx_path.string());
  }
  if (root["algorithm"]) {c.algorithm = root["algorithm"].as<std::string>();}
  const auto pi = root["policy_interface"];
  c.policy_period_s = pi["timing"]["policy_period_s"].as<double>();
  if (std::abs(c.policy_period_s - 0.02) > 1.0e-6) {
    throw std::runtime_error("Only 50 Hz (0.02s) policies are supported");
  }
  const auto hist = pi["history"];
  c.history_frames = hist["frames"].as<std::size_t>();
  parse_history_flags(hist["order"].as<std::string>(), hist["initial_padding"].as<std::string>(), c);

  const auto obs = pi["observation"];
  c.input_name = obs["name"].as<std::string>();
  c.frame_dim = obs["frame_dim"].as<std::size_t>();
  c.observation_clip = obs["clip_abs"].as<double>();
  c.frame_layout.clear();
  std::size_t covered = 0U;
  for (const auto & f : obs["frame_layout"]) {
    std::size_t exp_dim = 0U;
    ObservationTerm term;
    term.kind = parse_term_kind(f["name"].as<std::string>(), exp_dim);
    term.offset = f["offset"].as<std::size_t>();
    term.size = f["size"].as<std::size_t>();
    if (term.size != exp_dim || term.offset + term.size > c.frame_dim) {
      throw std::runtime_error("Invalid frame_layout segment in control.json");
    }
    term.scale = parse_scale_arr(f["scale"], term.size);
    c.frame_layout.push_back(term);
    covered += term.size;
  }
  if (covered != c.frame_dim) {throw std::runtime_error("frame_layout total size != frame_dim");}

  const auto act = pi["action"];
  c.output_name = act["name"].as<std::string>();
  c.action_clip = act["clip_abs"].as<double>();
  c.policy_to_ros = build_joint_map(act["joint_order"].as<std::vector<std::string>>());
  c.action_scales = read_joints12(act, "position_scale_rad_per_unit", c.policy_to_ros);

  const auto actuation = pi["actuation"];
  c.defaults = read_joints12(actuation, "default_joint_positions_rad", c.policy_to_ros);
  c.p = read_joints12(actuation, "kp_nm_per_rad", c.policy_to_ros);
  c.d = read_joints12(actuation, "kd_nm_s_per_rad", c.policy_to_ros);
  c.target_rates = read_joints12(actuation, "joint_target_velocity_limits_rad_s", c.policy_to_ros);
  c.joint_limit_factor = actuation["joint_target_limit_factor"].as<double>();
  read_limits12(root["robot_urdf"]["joint_position_limits_rad"], c.policy_to_ros, c);

  if (const auto cmd = pi["command"]; cmd && cmd["acceleration_limits"]) {
    const auto acc = cmd["acceleration_limits"].as<std::vector<double>>();
    if (acc.size() == 3U) {std::copy(acc.begin(), acc.end(), c.command_acceleration_limits.begin());}
  }
  c.release_id = root["model_label"] ? root["model_label"].as<std::string>() : onnx_path.stem().string();
}

void load_policy_config_json(
  const YAML::Node & root, std::filesystem::path & onnx_path, PolicyContract & c)
{
  const auto meta = root["meta"];
  if (meta && meta["onnx_file"]) {
    onnx_path = onnx_path.parent_path() / meta["onnx_file"].as<std::string>();
  }
  if (!std::filesystem::is_regular_file(onnx_path)) {
    throw std::runtime_error("Missing ONNX model: " + onnx_path.string());
  }
  if (meta && meta["onnx_sha256"] &&
    compute_sha256(onnx_path) != meta["onnx_sha256"].as<std::string>())
  {
    throw std::runtime_error("ONNX SHA-256 mismatch with policy_config.json: " + onnx_path.string());
  }
  if (meta && meta["algorithm"]) {c.algorithm = meta["algorithm"].as<std::string>();}

  c.input_name = root["onnx_io"]["input_name"].as<std::string>();
  c.output_name = root["onnx_io"]["output_name"].as<std::string>();

  const auto ctrl = root["control"];
  c.policy_period_s = ctrl["control_dt"].as<double>();
  if (std::abs(c.policy_period_s - 0.02) > 1.0e-6) {
    throw std::runtime_error("Only 50 Hz (control_dt=0.02) policies are supported");
  }
  const auto aclip = ctrl["action_clip"].as<std::vector<double>>();
  c.action_clip = std::max(std::abs(aclip.at(0)), std::abs(aclip.at(1)));

  const auto obs = root["observation"];
  c.frame_dim = obs["obs_dim"].as<std::size_t>();
  c.history_frames = obs["history_len"].as<std::size_t>();
  parse_history_flags(
    obs["history_order"].as<std::string>(),
    obs["history_init"] ? obs["history_init"].as<std::string>() : "zeros", c);
  const auto oclip = obs["obs_clip"].as<std::vector<double>>();
  c.observation_clip = std::max(std::abs(oclip.at(0)), std::abs(oclip.at(1)));

  c.frame_layout.clear();
  std::size_t offset = 0U;
  for (const auto & t : obs["terms"]) {
    std::size_t exp_dim = 0U;
    ObservationTerm term;
    term.kind = parse_term_kind(t["name"].as<std::string>(), exp_dim);
    term.offset = offset;
    term.size = t["dim"].as<std::size_t>();
    if (term.size != exp_dim) {throw std::runtime_error("Observation term dim mismatch");}
    term.scale = parse_scale_arr(t["scale"], term.size);
    offset += term.size;
    c.frame_layout.push_back(term);
  }
  if (offset != c.frame_dim) {throw std::runtime_error("terms sum != obs_dim");}

  const auto j = root["joints"];
  c.policy_to_ros = build_joint_map(j["names"].as<std::vector<std::string>>());
  c.defaults = read_joints12(j, "default_pos", c.policy_to_ros);
  c.action_scales = read_joints12(j, "action_scale", c.policy_to_ros);
  c.p = read_joints12(j, "kp", c.policy_to_ros);
  c.d = read_joints12(j, "kd", c.policy_to_ros);
  read_limits12(j["dof_pos_limits"], c.policy_to_ros, c);

  if (j["target_rates"]) {
    c.target_rates = read_joints12(j, "target_rates", c.policy_to_ros);
  } else {
    for (std::size_t leg = 0U; leg < 4U; ++leg) {
      c.target_rates[3 * leg + 0] = 30.0;
      c.target_rates[3 * leg + 1] = 30.0;
      c.target_rates[3 * leg + 2] = 25.0;
    }
  }
  c.joint_limit_factor = ctrl["joint_limit_factor"] ? ctrl["joint_limit_factor"].as<double>() : 1.0;
  c.release_id = (meta && meta["name"]) ? meta["name"].as<std::string>() : onnx_path.stem().string();
}

void verify_tensor(
  Ort::Session & sess, bool is_in, const std::string & target, std::int64_t exp_dim1)
{
  Ort::AllocatorWithDefaultOptions alloc;
  const std::size_t n = is_in ? sess.GetInputCount() : sess.GetOutputCount();
  for (std::size_t i = 0U; i < n; ++i) {
    const auto name = is_in ? sess.GetInputNameAllocated(i, alloc) : sess.GetOutputNameAllocated(i, alloc);
    if (target != name.get()) {continue;}
    const auto ti = is_in ? sess.GetInputTypeInfo(i) : sess.GetOutputTypeInfo(i);
    const auto info = ti.GetTensorTypeAndShapeInfo();
    const auto sh = info.GetShape();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || sh.size() != 2U ||
      !(sh[0] == 1 || sh[0] <= 0) || sh[1] != exp_dim1)
    {
      throw std::runtime_error("ONNX tensor shape/type mismatch for " + target);
    }
    return;
  }
  throw std::runtime_error("Tensor not found in ONNX graph: " + target);
}

}  // namespace

struct PolicyRuntime::Impl
{
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "dog_motion"};
  Ort::SessionOptions opts;
  Ort::MemoryInfo mem{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
  std::unique_ptr<Ort::Session> session;
  PolicyContract contract;
  std::array<std::int64_t, 2> in_shape{1, 0};
  std::array<std::int64_t, 2> out_shape{1, static_cast<std::int64_t>(kJointCount)};
  std::array<float, kJointCount> raw_out{};
  Ort::Value out_tensor{nullptr};

  Impl(const std::string & dir, int threads)
  {
    auto res = resolve_paths(dir);
    const auto root = YAML::LoadFile(res.json.string());
    if (res.schema == JsonSchema::ControlJson) {
      if (!std::filesystem::is_regular_file(res.onnx)) {
        throw std::runtime_error("Missing ONNX file: " + res.onnx.string());
      }
      load_control_json(root, res.onnx, contract);
    } else {
      load_policy_config_json(root, res.onnx, contract);
    }

    opts.SetIntraOpNumThreads(std::max(1, threads));
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session = std::make_unique<Ort::Session>(env, res.onnx.c_str(), opts);

    in_shape[1] = static_cast<std::int64_t>(contract.history_size());
    verify_tensor(*session, true, contract.input_name, in_shape[1]);
    verify_tensor(*session, false, contract.output_name, out_shape[1]);

    // Pre-bind output tensor to stack/member array once -> 0 malloc during Run().
    out_tensor = Ort::Value::CreateTensor<float>(
      mem, raw_out.data(), raw_out.size(), out_shape.data(), out_shape.size());
  }
};

PolicyRuntime::PolicyRuntime(const std::string & model_directory, int inference_threads)
: impl_(std::make_unique<Impl>(model_directory, inference_threads)) {}

PolicyRuntime::~PolicyRuntime() = default;

const PolicyContract & PolicyRuntime::contract() const noexcept {return impl_->contract;}

Actions PolicyRuntime::act(const float * history_data, std::size_t history_len)
{
  const auto & c = impl_->contract;
  if (history_len != c.history_size()) {
    throw std::runtime_error("History length mismatch in PolicyRuntime::act");
  }
  Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
    impl_->mem, const_cast<float *>(history_data), history_len,
    impl_->in_shape.data(), impl_->in_shape.size());
  const char * in_names[]{c.input_name.c_str()};
  const char * out_names[]{c.output_name.c_str()};
  impl_->session->Run(
    Ort::RunOptions{nullptr}, in_names, &in_tensor, 1U, out_names, &impl_->out_tensor, 1U);

  Actions out{};
  for (std::size_t p = 0U; p < kJointCount; ++p) {
    out[c.policy_to_ros[p]] = impl_->raw_out[p];
  }
  return out;
}

}  // namespace dog_motion
