// RCDog closed-loop validation using the official MuJoCo Simulate frontend.
#include <mujoco/mujoco.h>
#include <GLFW/glfw3.h>
#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>
#include "simulate.h"
#include "glfw_adapter.h"
#include "glfw_dispatch.h"
#include "lodepng.h"
#include "joint_target_limiter.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

using json = nlohmann::json;
using Vec3 = std::array<double, 3>;
namespace fs = std::filesystem;
namespace mj = mujoco;
constexpr int kJoints = 12, kProprio = 45, kHistory = 450, kPixels = 1500;
constexpr double kPi = 3.14159265358979323846;

static json ReadJson(const fs::path& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot read " + path.string());
  json value; f >> value; return value;
}
static void WriteJson(const fs::path& path, const json& value) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("Cannot write " + path.string());
  f << value.dump(2) << '\n';
}
static double Approach(double value, double target, double delta) {
  return value + std::clamp(target - value, -delta, delta);
}
static bool DriveKey(int key) {
  return key == GLFW_KEY_W || key == GLFW_KEY_S || key == GLFW_KEY_A ||
         key == GLFW_KEY_D || key == GLFW_KEY_Q || key == GLFW_KEY_E;
}

// MuJoCo BODY-local velocities use the principal inertia axes (ximat), which
// generally differ from the link axes. Isaac observations use link axes.
static void LinkFrameComVelocity(const mjModel* model,const mjData* data,int body,mjtNum* local) {
  mjtNum world[6];
  mj_objectVelocity(model,data,mjOBJ_BODY,body,world,0);
  const mjtNum* rotation=data->xmat+9*body;
  mju_mulMatTVec3(local,rotation,world);
  mju_mulMatTVec3(local+3,rotation,world+3);
}

// Accessed under Simulate::mtx, including callbacks from the render thread.
struct Input {
  std::array<bool, GLFW_KEY_LAST + 1> down{};
  bool teleop = true, cloud = true, depth = true, follow = true;
  bool reset = false, single_step = false, clear_command = false;
  int checkpoint = 0;
  double gear = .5;
  void Clear() { down.fill(false); clear_command = true; }
  Vec3 Target(const json& commands) const {
    if (!teleop) return {0, 0, 0};
    return {(int(down[GLFW_KEY_W]) - int(down[GLFW_KEY_S])) *
                commands.at("max_vx").get<double>() * gear,
            (int(down[GLFW_KEY_A]) - int(down[GLFW_KEY_D])) *
                commands.at("max_vy").get<double>() * gear,
            (int(down[GLFW_KEY_Q]) - int(down[GLFW_KEY_E])) *
                commands.at("max_wz").get<double>() * gear};
  }
};

class Policy {
 public:
  explicit Policy(const json& cfg)
      : env_(ORT_LOGGING_LEVEL_WARNING, "rcdog_sim2sim") {
    options_.SetIntraOpNumThreads(cfg.at("runtime").value("inference_threads", 2));
    options_.SetInterOpNumThreads(1);
    options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    policy_ = std::make_unique<Ort::Session>(env_,
        cfg.at("paths").at("policy").get<std::string>().c_str(), options_);
    sensor_ = std::make_unique<Ort::Session>(env_,
        cfg.at("paths").at("sensor_estimator").get<std::string>().c_str(), options_);
    Check(*policy_, {"proprio_hist", "high_feat"}, {"actions"},
          {{1,450},{1,512}}, {{1,12}});
    Check(*sensor_, {"prop_hist", "depth_stack", "hidden_in"},
          {"feature", "hidden_out", "depth_latent", "prop_hist_latent"},
          {{1,450},{1,2,25,60},{1,512}}, {{1,512},{1,512},{1,64},{1,32}});
    Reset();
  }
  void Reset() { hidden.fill(0); feature.fill(0); actions.fill(0); }
  void Estimate(std::array<float,kHistory>& proprio, std::vector<float>& depth) {
    const int64_t ph[] = {1,450}, ds[] = {1,2,25,60}, hs[] = {1,512};
    std::array<Ort::Value,3> in = {
      Tensor(proprio.data(),proprio.size(),ph,2),
      Tensor(depth.data(),depth.size(),ds,4), Tensor(hidden.data(),512,hs,2)};
    const char* names[] = {"prop_hist","depth_stack","hidden_in"};
    const char* outs[] = {"feature","hidden_out"};
    auto result = sensor_->Run(Ort::RunOptions{nullptr},names,in.data(),3,outs,2);
    std::copy_n(result[0].GetTensorData<float>(),512,feature.begin());
    std::copy_n(result[1].GetTensorData<float>(),512,hidden.begin());
    Finite(feature); Finite(hidden);
  }
  void Act(std::array<float,kHistory>& proprio) {
    const int64_t ph[] = {1,450}, fs[] = {1,512};
    std::array<Ort::Value,2> in = {
      Tensor(proprio.data(),proprio.size(),ph,2),Tensor(feature.data(),512,fs,2)};
    const char* names[] = {"proprio_hist","high_feat"};
    const char* outs[] = {"actions"};
    auto result = policy_->Run(Ort::RunOptions{nullptr},names,in.data(),2,outs,1);
    std::copy_n(result[0].GetTensorData<float>(),12,actions.begin()); Finite(actions);
  }
  std::array<float,512> hidden{}, feature{};
  std::array<float,12> actions{};
 private:
  Ort::Env env_; Ort::SessionOptions options_;
  std::unique_ptr<Ort::Session> policy_, sensor_;
  Ort::MemoryInfo mem_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
  Ort::Value Tensor(float* p,size_t n,const int64_t* shape,size_t rank) {
    return Ort::Value::CreateTensor<float>(mem_,p,n,shape,rank);
  }
  template<size_t N> static void Finite(const std::array<float,N>& a) {
    for (float x:a) if (!std::isfinite(x)) throw std::runtime_error("Non-finite ONNX output");
  }
  static void Check(Ort::Session& session, const std::vector<std::string>& inputs,
                    const std::vector<std::string>& outputs,
                    const std::vector<std::vector<int64_t>>& in_shapes,
                    const std::vector<std::vector<int64_t>>& out_shapes) {
    Ort::AllocatorWithDefaultOptions alloc;
    if (session.GetInputCount()!=inputs.size() || session.GetOutputCount()!=outputs.size())
      throw std::runtime_error("ONNX interface differs from the CTS student export");
    for (int side=0;side<2;++side) {
      auto& names=side?outputs:inputs; auto& shapes=side?out_shapes:in_shapes;
      for (size_t i=0;i<names.size();++i) {
        auto name=side?session.GetOutputNameAllocated(i,alloc):session.GetInputNameAllocated(i,alloc);
        auto info=side?session.GetOutputTypeInfo(i):session.GetInputTypeInfo(i);
        auto tensor=info.GetTensorTypeAndShapeInfo();
        if (name.get()!=names[i] || tensor.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            tensor.GetShape()!=shapes[i])
          throw std::runtime_error("Unexpected ONNX tensor: "+names[i]);
      }
    }
  }
};

struct CloudPoint { Vec3 world; float distance; };
struct Delivery { double release, capture; std::vector<float> image; };

class Runtime {
 public:
  Runtime(json config,mjModel* model,mjData* data,Input& input)
      : cfg(std::move(config)),m(model),d(data),keys(input),policy(cfg),
        rng(cfg.at("runtime").value("seed",0)) {
    const auto& keyboard=KeyboardCommands();
    keys.gear=keyboard.value("speed_scale",0.5);
    if (!std::isfinite(keys.gear) || keys.gear<0.1 || keys.gear>1.0)
      throw std::runtime_error("Keyboard speed scale must be within [0.1,1.0]");
    for (const char* axis:{"max_vx","max_vy","max_wz"}) {
      const double cap=keyboard.at(axis).get<double>();
      if (!std::isfinite(cap) || cap<0)
        throw std::runtime_error(std::string("Invalid keyboard cap for ")+axis);
    }
    const auto& r=cfg.at("robot"); const auto& s=cfg.at("sensor");
    auto names=r.at("joint_names").get<std::vector<std::string>>();
    if (names.size()!=12) throw std::runtime_error("Expected 12 configured joints");
    std::array<double,12> hard_lower{}, hard_upper{};
    std::array<bool,12> joint_limited{};
    for (int i=0;i<12;++i) {
      int id=mj_name2id(m,mjOBJ_JOINT,names[i].c_str());
      int act=mj_name2id(m,mjOBJ_ACTUATOR,names[i].c_str());
      if (id<0 || act<0) throw std::runtime_error("Missing joint or motor "+names[i]);
      if (m->jnt_type[id]!=mjJNT_HINGE || m->actuator_trnid[2*act]!=id)
        throw std::runtime_error("Joint actuator mapping differs: "+names[i]);
      qaddr[i]=m->jnt_qposadr[id]; vaddr[i]=m->jnt_dofadr[id]; actuator[i]=act;
      qdefault[i]=r.at("default_joint_positions").at(i);
      kp[i]=r.at("kp").at(i); kd[i]=r.at("kd").at(i); limit[i]=r.at("effort_limits").at(i);
      speed_limit[i]=r.at("velocity_limits").at(i);
      hard_lower[i]=m->jnt_range[2*id]; hard_upper[i]=m->jnt_range[2*id+1];
      joint_limited[i]=m->jnt_limited[id]!=0;
    }
    const auto& action_cfg=cfg.at("actions");
    const auto& scales=action_cfg.at("scale");
    if (scales.is_number()) {
      action_scales.fill(scales.get<double>());
    } else if (scales.is_array() && scales.size()==12) {
      action_scales=scales.get<std::array<double,12>>();
    } else {
      throw std::runtime_error("actions.scale must be numeric or contain exactly 12 joint scales");
    }
    const bool has_factor=action_cfg.contains("joint_target_limit_factor");
    const bool has_rates=action_cfg.contains("joint_target_velocity_limits");
    if (has_factor!=has_rates)
      throw std::runtime_error("Incomplete joint target contract: factor and velocity limits are both required");
    if (has_factor) {
      const auto& factor=action_cfg.at("joint_target_limit_factor");
      const auto& rates=action_cfg.at("joint_target_velocity_limits");
      if (factor.is_null()!=rates.is_null())
        throw std::runtime_error("Both joint target fields must be enabled or both null");
      if (!factor.is_null()) {
        if (!factor.is_number() || !rates.is_array() || rates.size()!=12)
          throw std::runtime_error("Expected numeric target factor and exactly 12 target velocity limits");
        for (const auto& rate:rates)
          if (!rate.is_number()) throw std::runtime_error("Target velocity limits must be numeric");
        target_limiter.Configure(factor.get<double>(),rates.get<std::array<double,12>>(),
          hard_lower,hard_upper,joint_limited);
      }
    }
    base=mj_name2id(m,mjOBJ_BODY,"base_link"); site=mj_name2id(m,mjOBJ_SITE,"odin1");
    if (base<0 || site<0) throw std::runtime_error("Missing base_link or odin1 site");
    int free_joint=m->body_jntadr[base];
    if (free_joint<0 || m->jnt_type[free_joint]!=mjJNT_FREE)
      throw std::runtime_error("RCDog base must have a free joint");
    base_q=m->jnt_qposadr[free_joint];
    dt=cfg.at("simulation").at("dt"); decimation=cfg.at("simulation").at("decimation");
    interval=s.at("update_interval"); period=s.at("period"); delay=s.at("depth_delay");
    if (decimation<1 || interval<1 || !(dt>0) || !(period>0) || delay<0 ||
        s.at("depth_stack")!=2 || s.at("rows")!=25 || s.at("cols")!=60 ||
        cfg.at("observations").at("num_history")!=10)
      throw std::runtime_error("Unsupported CTS history/depth dimensions or cadence");
    m->opt.timestep=dt;
    int rays_per_cell=s.at("rays_per_cell"), side_count=int(std::sqrt(rays_per_cell));
    if (side_count*side_count!=rays_per_cell || side_count<1)
      throw std::runtime_error("rays_per_cell must be a positive square");
    auto az=s.at("azimuth_deg").get<std::array<double,2>>();
    auto el=s.at("elevation_deg").get<std::array<double,2>>();
    for (int row=0;row<25;++row) for (int col=0;col<60;++col)
      for (int v=0;v<side_count;++v) for (int h=0;h<side_count;++h) {
        double a=(az[0]+(col+(h+.5)/side_count)*(az[1]-az[0])/60)*kPi/180;
        double e=(el[0]+(row+(v+.5)/side_count)*(el[1]-el[0])/25)*kPi/180;
        local_rays.push_back({std::cos(e)*std::cos(a),std::cos(e)*std::sin(a),std::sin(e)});
        ray_cell.push_back(row*60+col);
      }
    world_rays.resize(3*local_rays.size()); distances.resize(local_rays.size());
    geom_ids.resize(local_rays.size());
    delivered.assign(kPixels,1); network_depth.assign(2*kPixels,1);
    missing.assign(kPixels,false); probabilities.assign(kPixels,0); persistence.assign(kPixels,0);
    SetupMissing();
    fs::create_directories(cfg.at("paths").at("output_dir").get<std::string>());
    trace.open(fs::path(cfg.at("paths").at("output_dir").get<std::string>())/"telemetry.csv");
    trace << "time,vx_cmd,vy_cmd,wz_cmd,vx,vy,wz,x,y,z,policy_ms,estimator_ms,scan_id,frame_age_s,max_action,max_torque\n";
    Reset();
  }
  void Reset(bool pose=true) {
    if (pose) {
      mj_resetData(m,d);
      auto cps=cfg.at("scene").at("checkpoints");
      int index=std::clamp(keys.checkpoint,0,int(cps.size())-1);
      const auto& cp=cps.at(index);
      auto pos=cp.at("position").get<Vec3>();
      auto quat=cp.at("quaternion").get<std::array<double,4>>();
      for (int i=0;i<3;++i) d->qpos[base_q+i]=pos[i];
      for (int i=0;i<4;++i) d->qpos[base_q+3+i]=quat[i];
      for (int i=0;i<12;++i) d->qpos[qaddr[i]]=qdefault[i];
      if (cfg.at("runtime").contains("initial_angular_velocity_b")) {
        const auto angular=cfg.at("runtime").at("initial_angular_velocity_b").get<Vec3>();
        const int base_v=m->jnt_dofadr[m->body_jntadr[base]];
        for (int i=0;i<3;++i) d->qvel[base_v+3+i]=angular[i];
      }
      mj_forward(m,d);
    }
    // A native state/history load must not retain the preceding target ramp.
    std::array<double,12> actual{};
    for (int i=0;i<12;++i) actual[i]=d->qpos[qaddr[i]];
    target_limiter.Reset(actual,cfg.at("actions").at("target_clip").get<std::array<double,2>>());
    policy.Reset(); proprio.fill(0); previous_action.fill(0);
    command={0,0,0}; keys.Clear(); queue.clear(); cloud.clear();
    std::fill(delivered.begin(),delivered.end(),1); std::fill(missing.begin(),missing.end(),false);
    depth_buffer.assign(2+delay,std::vector<float>(kPixels,1));
    std::fill(network_depth.begin(),network_depth.end(),1);
    epoch=d->time; tick=0; policy_tick=0; next_scan=epoch+period; capture_time=-1;
    last_time=d->time; last_processed_time=-1; keys.reset=false; ++resets;
    // Isaac's first lazy sensor read after reset captures the t=0 pose.
    Scan();
  }
  const json& KeyboardCommands() const {
    const auto& runtime=cfg.at("runtime");
    return runtime.contains("keyboard")?runtime.at("keyboard"):cfg.at("commands");
  }
  void ZeroCommand() { command={0,0,0}; keys.Clear(); }
  void Step() {
    // A reset/history load performed through native UI invalidates recurrent state.
    if (std::abs(d->time-last_time)>dt*.1) Reset(d->time<dt*.5);
    if (std::abs(m->opt.timestep-dt)>1e-12)
      throw std::runtime_error("The saved policy requires its configured timestep; restart after changing simulation timing");
    mj_step1(m,d);
    if (d->time+1e-8>=next_scan) Scan();
    for (auto it=queue.begin();it!=queue.end();) {
      if (it->release<=d->time+1e-8) {
        if (it->capture>capture_time) { delivered=it->image; capture_time=it->capture; }
        it=queue.erase(it);
      } else ++it;
    }
    if (tick%decimation==0) Control();
    const auto clip=cfg.at("actions").at("target_clip").get<std::array<double,2>>();
    // Raw ONNX actions remain unchanged. Integrate target limits at every
    // physical dt (200 Hz), including held-action steps between policy calls.
    const auto targets=target_limiter.Apply(qdefault,policy.actions,action_scales,clip,dt);
    max_torque=0;
    for (int i=0;i<12;++i) {
      double target=targets[i];
      double torque=std::clamp(kp[i]*(target-d->qpos[qaddr[i]])-kd[i]*d->qvel[vaddr[i]],-limit[i],limit[i]);
      if (!std::isfinite(torque)) throw std::runtime_error("Non-finite PD torque");
      d->ctrl[actuator[i]]=torque; max_torque=std::max(max_torque,std::abs(torque));
    }
    mj_step2(m,d);
    // PhysX's configured joint maximum velocities have no direct MJCF field.
    // Apply the same bounds at the integration boundary and report activations.
    for (int i=0;i<12;++i) {
      double speed=d->qvel[vaddr[i]];
      if (std::abs(speed)>speed_limit[i]) {
        ++velocity_limit_hits;
        if (cfg.at("runtime").value("velocity_limits",true))
          d->qvel[vaddr[i]]=std::clamp(speed,-speed_limit[i],speed_limit[i]);
      }
    }
    mj_forward(m,d);
    for (int i=0;i<m->nq;++i) if (!std::isfinite(d->qpos[i])) throw std::runtime_error("Non-finite physics state");
    ++tick; ++total_steps; last_time=d->time;
    if (d->warning[mjWARN_BADQPOS].number || d->warning[mjWARN_BADQVEL].number || d->warning[mjWARN_BADQACC].number)
      throw std::runtime_error("MuJoCo reported unstable physics; see warnings");
    if (tick%decimation==0) Log();
  }
  void Control() {
    auto start=std::chrono::steady_clock::now();
    if (keys.clear_command) { command={0,0,0}; keys.clear_command=false; }
    Vec3 target=keys.Target(KeyboardCommands());
    if (cfg.at("runtime").contains("command") && !cfg.at("runtime").at("command").is_null())
      target=cfg.at("runtime").at("command").get<Vec3>();
    for (int i=0;i<3;++i) command[i]=Approach(command[i],target[i],(i==2?3.0:1.5)*dt*decimation);
    std::move_backward(proprio.begin(),proprio.end()-45,proprio.end());
    const auto& o=cfg.at("observations");
    mjtNum velocity[6]; LinkFrameComVelocity(m,d,base,velocity);
    const mjtNum* rot=d->xmat+9*base;
    for (int i=0;i<3;++i) proprio[i]=float(velocity[i]*o.at("angular_velocity_scale").get<double>());
    for (int i=0;i<3;++i) proprio[3+i]=float(-rot[6+i]*o.at("gravity_scale").get<double>());
    for (int i=0;i<2;++i) proprio[6+i]=float(command[i]*o.at("linear_command_scale").get<double>());
    proprio[8]=float(command[2]*o.at("angular_command_scale").get<double>());
    for (int i=0;i<12;++i) {
      proprio[9+i]=float((d->qpos[qaddr[i]]-qdefault[i])*o.at("joint_position_scale").get<double>());
      proprio[21+i]=float(d->qvel[vaddr[i]]*o.at("joint_velocity_scale").get<double>());
      proprio[33+i]=float(previous_action[i]*o.at("previous_action_scale").get<double>());
    }
    if (cfg.at("runtime").value("observation_noise",true) && o.at("enable_noise").get<bool>()) {
      for (int i=0;i<45;++i) {
        double amplitude=i<3?o.at("angular_velocity_noise").get<double>():
          i<6?o.at("gravity_noise").get<double>(): i>=9 && i<21?o.at("joint_position_noise").get<double>():
          i>=21 && i<33?o.at("joint_velocity_noise").get<double>():0;
        proprio[i]+=float((Uniform()*2-1)*amplitude);
      }
    }
    if (policy_tick%interval==0) {
      depth_buffer.erase(depth_buffer.begin()); depth_buffer.push_back(delivered);
      std::copy(depth_buffer[0].begin(),depth_buffer[0].end(),network_depth.begin());
      std::copy(depth_buffer[1].begin(),depth_buffer[1].end(),network_depth.begin()+kPixels);
      auto a=std::chrono::steady_clock::now(); policy.Estimate(proprio,network_depth);
      estimator_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-a).count();
      ++estimator_updates;
    }
    auto a=std::chrono::steady_clock::now(); policy.Act(proprio);
    policy_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-a).count();
    max_action=0;
    for (int i=0;i<12;++i) { previous_action[i]=policy.actions[i]; max_action=std::max(max_action,std::abs(double(policy.actions[i]))); }
    ++policy_tick; ++policy_updates;
    control_ms_total+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    max_policy_ms=std::max(max_policy_ms,policy_ms); max_estimator_ms=std::max(max_estimator_ms,estimator_ms);
  }
  void Scan() {
    const auto& s=cfg.at("sensor");
    const mjtNum* origin=d->site_xpos+3*site; const mjtNum* rotation=d->site_xmat+9*site;
    for (size_t i=0;i<local_rays.size();++i)
      mju_mulMatVec3(world_rays.data()+3*i,rotation,local_rays[i].data());
    const mjtByte groups[mjNGROUP]={1,0,0,0,0,0};
    // Infinite broad-phase cutoff avoids incorrectly culling a large ground geom
    // whose origin lies outside the finite sensor range. Filter true distances below.
    mj_multiRay(m,d,origin,world_rays.data(),groups,1,-1,geom_ids.data(),distances.data(),
                int(local_rays.size()),mjMAXVAL);
    double min_range=s.at("min_range"),max_range=s.at("max_range"),cast=s.at("cast_range");
    // Batch angular bounds can miss close faces. Recheck the network's range
    // with exact intersections; retain the batch returns for the distant cloud.
    std::vector<int> near_geoms;
    for (int g=0;g<m->ngeom;++g) {
      if (!groups[std::clamp(m->geom_group[g],0,mjNGROUP-1)]) continue;
      if (m->geom_matid[g]<0 && m->geom_rgba[4*g+3]==0) continue;
      if (m->geom_matid[g]>=0 && m->mat_rgba[4*m->geom_matid[g]+3]==0) continue;
      if (m->geom_type[g]!=mjGEOM_PLANE &&
          mju_dist3(d->geom_xpos+3*g,origin)>max_range+m->geom_rbound[g]) continue;
      near_geoms.push_back(g);
    }
    for (size_t i=0;i<local_rays.size();++i) for (int g:near_geoms) {
      const mjtNum* direction=world_rays.data()+3*i;
      double hit;
      if (m->geom_type[g]==mjGEOM_MESH) hit=mj_rayMesh(m,d,g,origin,direction);
      else if (m->geom_type[g]==mjGEOM_HFIELD) hit=mj_rayHfield(m,d,g,origin,direction);
      else hit=mju_rayGeom(d->geom_xpos+3*g,d->geom_xmat+9*g,m->geom_size+3*g,
                          origin,direction,m->geom_type[g]);
      if (hit>=0 && hit<=max_range && (distances[i]<0 || hit<distances[i])) {
        distances[i]=hit; geom_ids[i]=g;
      }
    }
    std::vector<float> ranges(kPixels,std::numeric_limits<float>::infinity()); cloud.clear();
    for (size_t i=0;i<distances.size();++i) {
      double range=distances[i];
      if (range<min_range || range>cast || !std::isfinite(range)) continue;
      int cell=ray_cell[i]; ranges[cell]=std::min(ranges[cell],float(range));
      cloud.push_back({{origin[0]+range*world_rays[3*i],origin[1]+range*world_rays[3*i+1],
                       origin[2]+range*world_rays[3*i+2]},float(range)});
    }
    ++scans;
    std::vector<float> image(kPixels,1);
    std::normal_distribution<double> gaussian(0,s.at("noise_std").get<double>());
    int block=s.at("correlated_block_size"); if (block<1) throw std::runtime_error("Invalid correlated block size");
    std::vector<double> uniforms(((25+block-1)/block)*((60+block-1)/block));
    for (auto& u:uniforms) u=Uniform();
    for (int row=0;row<25;++row) for (int col=0;col<60;++col) {
      int i=row*60+col;
      double p=probabilities[i],q=persistence[i],enter=p*(1-q)/std::max(1-p,1e-6);
      missing[i]=uniforms[(row/block)*((60+block-1)/block)+col/block]<(missing[i]?q:enter) || p>=1;
      double range=ranges[i]+(cfg.at("runtime").value("sensor_noise",true)?gaussian(rng):0);
      if (std::isfinite(range) && range>=min_range &&
          !(cfg.at("runtime").value("sensor_noise",true) && missing[i]))
        image[i]=float(std::min(range,max_range)/max_range);
    }
    if (Uniform()>=s.at("frame_drop_probability").get<double>() || !cfg.at("runtime").value("sensor_noise",true)) {
      auto latency=s.at("latency_range_s").get<std::array<double,2>>();
      double lag=cfg.at("runtime").value("sensor_noise",true)?latency[0]+Uniform()*(latency[1]-latency[0]):0;
      queue.push_back({d->time+lag,d->time,std::move(image)});
    }
    next_scan=epoch+(std::floor((d->time-epoch+1e-8)/period)+1)*period;
    last_ranges=std::move(ranges);
  }
  json Summary() const {
    return {{"physics_steps",total_steps},{"policy_updates",policy_updates},{"estimator_updates",estimator_updates},
      {"scans",scans},{"resets",resets},{"velocity_limit_hits",velocity_limit_hits},{"sim_time",d->time},{"base_position",{d->xpos[3*base],d->xpos[3*base+1],d->xpos[3*base+2]}},
      {"max_policy_ms",max_policy_ms},{"max_estimator_ms",max_estimator_ms},
      {"mean_control_ms",policy_updates?control_ms_total/policy_updates:0},{"last_command",command},
      {"last_proprio",proprio},{"last_actions",policy.actions},{"last_network_depth",network_depth},
      {"joint_target_limiter_enabled",target_limiter.enabled()},
      {"joint_target_angle_limit_hits",target_limiter.angle_limit_hits()},
      {"joint_target_rate_limit_hits",target_limiter.rate_limit_hits()},
      {"last_joint_targets",target_limiter.targets()},
      {"cloud_points",cloud.size()},{"seed",cfg.at("runtime").value("seed",0)}};
  }
  void Save(const std::string& error="") {
    if (trace.is_open()) trace.flush();
    auto summary=Summary(); summary["error"]=error;
    WriteJson(fs::path(cfg.at("paths").at("output_dir").get<std::string>())/"summary.json",summary);
  }
  json cfg; mjModel* m; mjData* d; Input& keys; Policy policy;
  std::vector<CloudPoint> cloud; std::vector<float> network_depth,last_ranges;
  Vec3 command{};
  double policy_ms=0,estimator_ms=0,capture_time=-1,max_action=0,max_torque=0,dt=0;
  double epoch=0,next_scan=0,last_time=0,last_processed_time=-1;
  uint64_t tick=0,policy_tick=0,total_steps=0,scans=0,policy_updates=0,estimator_updates=0,resets=0,velocity_limit_hits=0;
  int base=-1,site=-1,base_q=0,decimation=4,interval=5,delay=1;
 private:
  std::array<int,12> qaddr{},vaddr{},actuator{};
  std::array<double,12> qdefault{},kp{},kd{},limit{},speed_limit{},action_scales{};
  rcdog::JointTargetLimiter target_limiter;
  std::array<float,kHistory> proprio{}; std::array<float,12> previous_action{};
  std::vector<Vec3> local_rays; std::vector<mjtNum> world_rays,distances;
  std::vector<int> geom_ids,ray_cell; std::vector<bool> missing;
  std::vector<float> probabilities,persistence,delivered;
  std::vector<std::vector<float>> depth_buffer; std::vector<Delivery> queue;
  std::mt19937 rng; std::ofstream trace;
  double period=1./15,max_policy_ms=0,max_estimator_ms=0,control_ms_total=0;
  double Uniform() { return std::generate_canonical<double,53>(rng); }
  void SetupMissing() {
    const auto& s=cfg.at("sensor");
    if (!s.contains("profile_data") || s.at("profile_data").is_null()) return;
    const auto& profile=s.at("profile_data");
    double source_period=profile.at("nominal_period_s");
    for (int row=0;row<25;++row) for (int col=0;col<60;++col) {
      double ep=profile.at("empirical_empty_probability").at(row).at(col);
      double eq=profile.at("empirical_empty_persistence").at(row).at(col);
      double corr=ep<1-1e-6?std::clamp((eq-ep)/std::max(1-ep,1e-6),0.,.95):0;
      corr=std::pow(corr,period/source_period);
      double p=std::min(ep*s.at("missing_strength").get<double>(),s.at("missing_probability_cap").get<double>());
      probabilities[row*60+col]=float(p); persistence[row*60+col]=float(p+(1-p)*corr);
    }
  }
  void Log() {
    mjtNum vel[6]; LinkFrameComVelocity(m,d,base,vel);
    trace << std::setprecision(10) << d->time << ',' << command[0] << ',' << command[1] << ',' << command[2]
      << ',' << vel[3] << ',' << vel[4] << ',' << vel[2] << ',' << d->xpos[3*base] << ',' << d->xpos[3*base+1]
      << ',' << d->xpos[3*base+2] << ',' << policy_ms << ',' << estimator_ms << ',' << scans << ','
      << (capture_time<0?-1:d->time-capture_time) << ',' << max_action << ',' << max_torque << '\n';
  }
};

class NativeAdapter : public mj::GlfwAdapter {
 public:
  explicit NativeAdapter(Input& input):keys(input) { window=glfwGetCurrentContext(); }
  mj::Simulate* sim=nullptr;
  GLFWwindow* window=nullptr;
  void PollEvents() override {
    mj::GlfwAdapter::PollEvents();
    if (!glfwGetWindowAttrib(window,GLFW_FOCUSED)) keys.Clear();
    if (sim && (sim->ui0.editsect || sim->ui1.editsect)) keys.Clear();
  }
 protected:
  void OnKey(int key,int scancode,int act) override {
    if (!sim) { mj::GlfwAdapter::OnKey(key,scancode,act); return; }
    bool editing=sim->ui0.editsect || sim->ui1.editsect;
    bool modified=IsAltKeyPressed() || IsCtrlKeyPressed() || IsShiftKeyPressed();
    if (key>=0 && key<=GLFW_KEY_LAST && act==GLFW_RELEASE) keys.down[key]=false;
    if (!editing && !modified) {
      if (act==GLFW_PRESS) {
        if (key==GLFW_KEY_F8) { keys.teleop=!keys.teleop; keys.Clear(); return; }
        if (key==GLFW_KEY_F9) { keys.cloud=!keys.cloud; return; }
        if (key==GLFW_KEY_F10) { keys.depth=!keys.depth; return; }
        if (key==GLFW_KEY_F11) { keys.follow=!keys.follow; return; }
        if (key==GLFW_KEY_BACKSPACE) { keys.reset=true; keys.Clear(); return; }
        if (key==GLFW_KEY_RIGHT && !sim->run) { keys.single_step=true; return; }
        if (key==GLFW_KEY_SPACE) keys.Clear();
        if (key==GLFW_KEY_ESCAPE) keys.follow=false;
      }
      if (keys.teleop && DriveKey(key)) {
        // A held key must be pressed again after focus loss, pause or mode switch.
        if (sim->run && act==GLFW_PRESS) keys.down[key]=true;
        return;
      }
    }
    if (!editing && IsCtrlKeyPressed() && !IsAltKeyPressed() && !IsShiftKeyPressed() && act==GLFW_PRESS) {
      if (key>=GLFW_KEY_0 && key<=GLFW_KEY_9) {
        int selected=key-GLFW_KEY_0;
        keys.checkpoint=selected; keys.reset=true; keys.Clear(); return;
      }
      if (key==GLFW_KEY_UP) { keys.gear=std::min(1.,keys.gear+.1); return; }
      if (key==GLFW_KEY_DOWN) { keys.gear=std::max(.1,keys.gear-.1); return; }
    }
    mj::GlfwAdapter::OnKey(key,scancode,act);
  }
 private:
  Input& keys;
};

static void AddCloud(mj::Simulate* sim,Runtime& rt) {
  const mj::MutexLock lock(sim->mtx);
  if (!rt.keys.cloud) return;
  size_t max_points=rt.cfg.at("runtime").value("max_points",2200);
  if (!max_points) return;
  size_t stride=std::max<size_t>(1,(rt.cloud.size()+max_points-1)/max_points);
  const mjtNum size[3]={.012,0,0},identity[9]={1,0,0,0,1,0,0,0,1};
  double range_max=rt.cfg.at("sensor").at("cast_range");
  for (size_t i=0;i<rt.cloud.size() && sim->scn.ngeom<sim->scn.maxgeom;i+=stride) {
    const auto& p=rt.cloud[i]; float t=std::clamp(float(p.distance/range_max),0.f,1.f);
    float rgba[4]={1-t,.4f+.5f*t,t,1};
    auto& geom=sim->scn.geoms[sim->scn.ngeom++];
    mjv_initGeom(&geom,mjGEOM_SPHERE,size,p.world.data(),identity,rgba);
    geom.category=mjCAT_DECOR; geom.objtype=mjOBJ_UNKNOWN; geom.objid=-1;
    geom.emission=.4f;
  }
}

static void Overlay(mj::Simulate* sim,mjrRect rect,Runtime& rt) {
  const mj::MutexLock lock(sim->mtx);
  const auto& selection=rt.cfg.at("selection");
  const auto& keyboard=rt.KeyboardCommands();
  const bool fixed_command=rt.cfg.at("runtime").contains("command") && !rt.cfg.at("runtime").at("command").is_null();
  std::ostringstream text;
  text << "RCDog | " << (fixed_command?"FIXED COMMAND":(rt.keys.teleop?"TELEOP":"NATIVE KEYS"))
    << " | " << (sim->run?"RUN":"PAUSED") << " | keyboard gear " << int(rt.keys.gear*100) << "%\n"
    << std::fixed << std::setprecision(2)
    << "keyboard caps: vx " << keyboard.at("max_vx").get<double>()
    << " m/s  vy " << keyboard.at("max_vy").get<double>()
    << " m/s  wz " << keyboard.at("max_wz").get<double>() << " rad/s\n"
    << "W/S forward/back  A/D strafe  Q/E turn  F8 native/teleop\n"
    << "F9 cloud  F10 depth  F11 follow  Ctrl+Up/Down speed\n"
    << "Space pause  Backspace reset  Ctrl+0..9 terrain entrances\n"
    << "run: " << fs::path(selection.at("run_dir").get<std::string>()).filename().string()
    << " | " << (selection.at("source_checkpoint").is_null()?"legacy export":fs::path(selection.at("source_checkpoint").get<std::string>()).filename().string()) << '\n'
    << "terrain: " << rt.cfg.at("scene").at("terrain").get<std::string>() << " | spawn " << rt.keys.checkpoint
    << " | difficulty " << rt.cfg.at("scene").at("difficulty").get<double>() << '\n'
    << std::fixed << std::setprecision(2) << "cmd: " << rt.command[0] << " " << rt.command[1] << " " << rt.command[2]
    << " | z " << rt.d->xpos[3*rt.base+2] << " | cloud " << rt.cloud.size() << '\n'
    << "policy " << rt.policy_ms << "ms | estimator " << rt.estimator_ms << "ms | scan age "
    << (rt.capture_time<0?-1:1000*(rt.d->time-rt.capture_time)) << "ms";
  mjr_overlay(mjFONT_NORMAL,mjGRID_TOPLEFT,rect,text.str().c_str(),nullptr,&sim->platform_ui->mjr_context());
  if (!rt.keys.depth) return;
  const int scale=4,w=60*scale,h=25*scale;
  if (rect.width<w*2+30 || rect.height<h+180) return;
  for (int channel=0;channel<2;++channel) {
    std::vector<unsigned char> rgb(w*h*3);
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
      float value=rt.network_depth[channel*kPixels+(y/scale)*60+x/scale];
      unsigned char c=static_cast<unsigned char>(std::clamp(value,0.f,1.f)*255);
      int p=(y*w+x)*3; rgb[p]=c; rgb[p+1]=c; rgb[p+2]=c;
    }
    mjrRect viewport{rect.left+10+channel*(w+10),rect.bottom+25,w,h};
    mjr_drawPixels(rgb.data(),nullptr,viewport,&sim->platform_ui->mjr_context());
  }
  mjr_overlay(mjFONT_NORMAL,mjGRID_BOTTOMLEFT,rect,"Network depth: older frame                  newer frame (both delayed)",nullptr,&sim->platform_ui->mjr_context());
}

static void Screenshot(mj::Simulate* sim,const std::string& path) {
  if (path.empty()) return;
  auto [w,h]=sim->platform_ui->GetFramebufferSize();
  std::vector<unsigned char> raw(w*h*3),flipped(raw.size());
  mjr_setBuffer(mjFB_WINDOW,&sim->platform_ui->mjr_context());
  mjrRect rect{0,0,w,h}; mjr_readPixels(raw.data(),nullptr,rect,&sim->platform_ui->mjr_context());
  for (int row=0;row<h;++row) std::copy_n(raw.data()+row*w*3,w*3,flipped.data()+(h-1-row)*w*3);
  auto err=lodepng_encode24_file(path.c_str(),flipped.data(),w,h);
  if (err) throw std::runtime_error("Screenshot error: "+std::to_string(err));
}

int main(int argc,char** argv) {
  try {
    if (argc!=3 || std::string(argv[1])!="--config") {
      std::cerr << "Use the Python sim2sim.py launcher, or --config runtime.json\n"; return 2;
    }
    json cfg=ReadJson(argv[2]);
    char error[2048]={0};
    std::unique_ptr<mjModel,decltype(&mj_deleteModel)> model(
      mj_loadXML(cfg.at("paths").at("scene_xml").get<std::string>().c_str(),nullptr,error,sizeof(error)),mj_deleteModel);
    if (!model) throw std::runtime_error(error);
    std::unique_ptr<mjData,decltype(&mj_deleteData)> data(mj_makeData(model.get()),mj_deleteData);
    Input input; Runtime rt(cfg,model.get(),data.get(),input);
    const bool headless=cfg.at("runtime").value("headless",false);
    const double duration=cfg.at("runtime").value("duration",0.);
    std::cout << "MuJoCo " << mj_versionString() << " | RCDog | physics " << 1/rt.dt
      << "Hz | policy " << 1/(rt.dt*rt.decimation) << "Hz | estimator " << 1/(rt.dt*rt.decimation*rt.interval) << "Hz\n";
    if (headless) {
      if (!(duration>0)) throw std::runtime_error("--headless needs a positive duration");
      try { while (data->time+rt.dt*.1<duration) rt.Step(); rt.Save(); }
      catch (const std::exception& e) { rt.Save(e.what()); throw; }
      std::cout << "Completed " << rt.total_steps << " physics steps, " << rt.policy_updates
        << " policy updates, " << rt.scans << " scans\n"; return 0;
    }
    mjvCamera cam; mjvOption opt; mjvPerturb pert;
    mjv_defaultCamera(&cam); mjv_defaultOption(&opt); mjv_defaultPerturb(&pert);
    auto adapter=std::make_unique<NativeAdapter>(input); auto* window=adapter.get();
    auto sim=std::make_unique<mj::Simulate>(std::move(adapter),&cam,&opt,&pert,false);
    window->sim=sim.get();
    std::string thread_error; bool screenshot_done=false,initial_camera=false,last_follow=true;
    sim->scene_callback=[&](mj::Simulate* s){ AddCloud(s,rt); };
    sim->overlay_callback=[&](mj::Simulate* s,mjrRect r){
      Overlay(s,r,rt);
      const mj::MutexLock lock(s->mtx);
      if (duration>0 && rt.d->time+rt.dt*.1>=duration) {
        if (!screenshot_done) { Screenshot(s,cfg.at("runtime").value("screenshot",std::string{})); screenshot_done=true; }
        s->exitrequest.store(1);
      }
    };
    std::thread physics([&]{
      try {
        sim->LoadMessage("RCDog sim2sim"); sim->Load(model.get(),data.get(),"RCDog sim2sim");
        auto deadline=std::chrono::steady_clock::now(); bool was_running=true;
        while (!sim->exitrequest.load()) {
          double seconds=rt.dt;
          {
            const mj::MutexLock lock(sim->mtx);
            if (sim->droploadrequest.exchange(0) || sim->uiloadrequest.exchange(0)) {
              // Models are immutable within a run; reload the selected scene, not a foreign XML.
              input.reset=true; sim->LoadMessageClear();
              std::strncpy(sim->load_error,"Scene/model selection is fixed; restart sim2sim.py to load another model.",sizeof(sim->load_error)-1);
            }
            if (input.reset) rt.Reset();
            if (std::abs(rt.d->time-rt.last_time)>rt.dt*.1) rt.Reset(rt.d->time<rt.dt*.5);
            if (!sim->run && was_running) rt.ZeroCommand();
            if (sim->run || input.single_step) {
              input.single_step=false;
              mju_zero(data->xfrc_applied,6*model->nbody);
              mjv_applyPerturbPose(model.get(),data.get(),&sim->pert,0);
              mjv_applyPerturbForce(model.get(),data.get(),&sim->pert);
              rt.Step(); sim->AddToHistory();
            } else { mj_forward(model.get(),data.get()); deadline=std::chrono::steady_clock::now(); }
            was_running=sim->run;
            if (!initial_camera) {
              sim->opt.geomgroup[0]=1; sim->opt.geomgroup[3]=1; sim->opt.geomgroup[4]=0;
              sim->cam.type=mjCAMERA_TRACKING; sim->cam.trackbodyid=rt.base;
              sim->cam.distance=3.5; sim->cam.azimuth=135; sim->cam.elevation=-22;
              initial_camera=true; last_follow=input.follow;
            } else if (input.follow!=last_follow) {
              sim->cam.type=input.follow?mjCAMERA_TRACKING:mjCAMERA_FREE;
              if (input.follow) sim->cam.trackbodyid=rt.base;
              last_follow=input.follow;
            }
            double speed=mj::Simulate::percentRealTime[sim->real_time_index]/100.;
            seconds=rt.dt/std::max(speed,.001);
          }
          deadline+=std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
          auto now=std::chrono::steady_clock::now();
          if (deadline<now-std::chrono::milliseconds(100)) deadline=now;
          std::this_thread::sleep_until(deadline);
        }
      } catch (const std::exception& e) { thread_error=e.what(); sim->exitrequest.store(1); }
    });
    std::exception_ptr render_error;
    try { sim->RenderLoop(); } catch (...) { render_error=std::current_exception(); }
    sim->exitrequest.store(1);
    {
      const mj::MutexLock lock(sim->mtx);
      sim->loadrequest=0;
      sim->cond_loadrequest.notify_all();
    }
    physics.join();
    std::string failure=thread_error;
    if (render_error) {
      try { std::rethrow_exception(render_error); }
      catch (const std::exception& e) { failure=e.what(); }
      catch (...) { failure="Unknown native rendering error"; }
    }
    rt.Save(failure);
    if (render_error) std::rethrow_exception(render_error);
    if (!thread_error.empty()) throw std::runtime_error(thread_error);
    return 0;
  } catch (const std::exception& e) { std::cerr << "[ERROR] " << e.what() << '\n'; return 1; }
}
