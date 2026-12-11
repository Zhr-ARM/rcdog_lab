#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>

#include <geometry_msgs/msg/twist.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joy.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>

namespace dog_teleop
{

class DogTeleopNode final : public rclcpp::Node
{
public:
  DogTeleopNode() : Node("dog_teleop_node")
  {
    const auto joy_topic = declare_parameter<std::string>("joy_topic", "/joy");
    const auto posture_topic = declare_parameter<std::string>("posture_topic", "/dog_motion/posture");
    const auto cmd_vel_topic = declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
    const auto estop_topic = declare_parameter<std::string>("estop_topic", "/dog_motion/estop");

    toggle_btn_idx_ = static_cast<int>(declare_parameter<int>("toggle_button", 0));      // A
    lie_btn_idx_ = static_cast<int>(declare_parameter<int>("lie_button", 1));            // B
    kin_btn_idx_ = static_cast<int>(declare_parameter<int>("kinematic_button", 2));      // X
    stand_btn_idx_ = static_cast<int>(declare_parameter<int>("stand_button", 3));        // Y
    estop_btn_idx_ = static_cast<int>(declare_parameter<int>("estop_button", 5));        // RB

    fwd_axis_ = static_cast<int>(declare_parameter<int>("forward_axis", 1));
    lat_axis_ = static_cast<int>(declare_parameter<int>("lateral_axis", 0));
    turn_axis_ = static_cast<int>(declare_parameter<int>("turn_axis", 3));

    max_vx_ = declare_parameter<double>("max_vx", 0.50);
    max_vy_ = declare_parameter<double>("max_vy", 0.25);
    max_wz_ = declare_parameter<double>("max_wz", 0.70);
    min_vx_ = std::clamp(declare_parameter<double>("min_vx", 0.0), 0.0, std::max(0.0, max_vx_));
    min_vy_ = std::clamp(declare_parameter<double>("min_vy", 0.0), 0.0, std::max(0.0, max_vy_));
    min_wz_ = std::clamp(declare_parameter<double>("min_wz", 0.0), 0.0, std::max(0.0, max_wz_));
    fwd_sign_ = declare_parameter<double>("forward_sign", 1.0);
    lat_sign_ = declare_parameter<double>("lateral_sign", -1.0);
    turn_sign_ = declare_parameter<double>("turn_sign", 1.0);
    deadzone_ = declare_parameter<double>("deadzone", 0.08);
    debounce_s_ = declare_parameter<double>("debounce_s", 0.30);
    joy_timeout_s_ = declare_parameter<double>("joy_timeout_s", 0.50);
    const double rate_hz = std::max(1.0, declare_parameter<double>("publish_rate_hz", 50.0));

    posture_pub_ = create_publisher<std_msgs::msg::String>(posture_topic, rclcpp::QoS(1).reliable());
    cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic, rclcpp::QoS(1));
    estop_pub_ = create_publisher<std_msgs::msg::Bool>(estop_topic, rclcpp::QoS(1).reliable());

    joy_sub_ = create_subscription<sensor_msgs::msg::Joy>(
      joy_topic, rclcpp::QoS(10).reliable(),
      [this](const sensor_msgs::msg::Joy::SharedPtr msg) {on_joy(*msg);});

    cmd_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0 / rate_hz)),
      [this] {publish_cmd_vel();});

    RCLCPP_INFO(get_logger(),
      "Teleop ready: A=toggle, B=lie, Y=stand, X=kinematic, RB=estop (max=[%.2f,%.2f,%.2f])",
      max_vx_, max_vy_, max_wz_);
  }

private:
  using Clock = std::chrono::steady_clock;

  struct BtnState
  {
    bool released_seen{false};
    bool last_pressed{false};
    bool triggered_once{false};
    Clock::time_point last_trigger{};
  };

  bool detect_edge(const sensor_msgs::msg::Joy & msg, int idx, BtnState & st)
  {
    if (idx < 0 || static_cast<std::size_t>(idx) >= msg.buttons.size()) {return false;}
    const bool pressed = msg.buttons[static_cast<std::size_t>(idx)] != 0;
    if (!pressed) {
      st.released_seen = true;
      st.last_pressed = false;
      return false;
    }
    bool fire = false;
    if (st.released_seen && !st.last_pressed) {
      const auto now = Clock::now();
      const double age = st.triggered_once ?
        std::chrono::duration<double>(now - st.last_trigger).count() : debounce_s_ + 1.0;
      if (age >= debounce_s_) {
        st.last_trigger = now;
        st.triggered_once = true;
        fire = true;
      }
    }
    st.last_pressed = true;
    return fire;
  }

  double read_axis(const sensor_msgs::msg::Joy & msg, int idx) const
  {
    if (idx < 0 || static_cast<std::size_t>(idx) >= msg.axes.size()) {return 0.0;}
    const double raw = msg.axes[static_cast<std::size_t>(idx)];
    if (!std::isfinite(raw)) {return 0.0;}
    const double c = std::clamp(raw, -1.0, 1.0);
    if (std::abs(c) <= deadzone_) {return 0.0;}
    return (c >= 0.0 ? 1.0 : -1.0) * (std::abs(c) - deadzone_) / std::max(1.0e-6, 1.0 - deadzone_);
  }

  void send_posture(const char * action)
  {
    std_msgs::msg::String msg;
    msg.data = action;
    posture_pub_->publish(msg);
    RCLCPP_INFO(get_logger(), "Sent posture/mode command: %s", action);
  }

  void on_joy(const sensor_msgs::msg::Joy & msg)
  {
    last_joy_time_ = Clock::now();
    joy_received_ = true;

    const double ux = read_axis(msg, fwd_axis_) * fwd_sign_;
    const double uy = read_axis(msg, lat_axis_) * lat_sign_;
    const double uz = read_axis(msg, turn_axis_) * turn_sign_;

    double vx = ux * max_vx_;
    double vy = uy * max_vy_;
    const double r_xy = std::hypot(ux, uy);
    if (r_xy > 1.0e-6) {
      const double f_min = std::hypot(
        max_vx_ > 1.0e-6 ? (ux / r_xy) * (min_vx_ / max_vx_) : 0.0,
        max_vy_ > 1.0e-6 ? (uy / r_xy) * (min_vy_ / max_vy_) : 0.0);
      if (f_min > 0.0 && r_xy < 1.0) {
        const double scale = (f_min + (1.0 - f_min) * r_xy) / r_xy;
        vx = std::clamp(vx * scale, -max_vx_, max_vx_);
        vy = std::clamp(vy * scale, -max_vy_, max_vy_);
      }
    }
    double wz = uz * max_wz_;
    if (r_xy <= 1.0e-6 && std::abs(uz) > 1.0e-6 && min_wz_ > 0.0) {
      wz = (uz >= 0.0 ? 1.0 : -1.0) * (min_wz_ + std::abs(uz) * (max_wz_ - min_wz_));
    }
    latest_vx_ = vx;
    latest_vy_ = vy;
    latest_wz_ = wz;

    if (detect_edge(msg, estop_btn_idx_, estop_btn_)) {
      std_msgs::msg::Bool stop;
      stop.data = true;
      estop_pub_->publish(stop);
      RCLCPP_ERROR(get_logger(), "RB emergency stop pressed -> locking pure damping!");
      return;
    }
    if (detect_edge(msg, toggle_btn_idx_, toggle_btn_)) {send_posture("toggle");}
    if (detect_edge(msg, lie_btn_idx_, lie_btn_)) {send_posture("lie");}
    if (detect_edge(msg, stand_btn_idx_, stand_btn_)) {send_posture("stand");}
    if (detect_edge(msg, kin_btn_idx_, kin_btn_)) {send_posture("toggle_kinematic");}
  }

  void publish_cmd_vel()
  {
    geometry_msgs::msg::Twist twist;
    if (joy_received_ &&
      std::chrono::duration<double>(Clock::now() - last_joy_time_).count() <= joy_timeout_s_)
    {
      twist.linear.x = latest_vx_;
      twist.linear.y = latest_vy_;
      twist.angular.z = latest_wz_;
    }
    cmd_vel_pub_->publish(twist);
  }

  int toggle_btn_idx_{0}, lie_btn_idx_{1}, kin_btn_idx_{2}, stand_btn_idx_{3}, estop_btn_idx_{5};
  int fwd_axis_{1}, lat_axis_{0}, turn_axis_{3};
  double max_vx_{0.50}, max_vy_{0.25}, max_wz_{0.70};
  double min_vx_{0.0}, min_vy_{0.0}, min_wz_{0.0};
  double fwd_sign_{1.0}, lat_sign_{-1.0}, turn_sign_{1.0};
  double deadzone_{0.08}, debounce_s_{0.30}, joy_timeout_s_{0.50};

  BtnState toggle_btn_{}, lie_btn_{}, kin_btn_{}, stand_btn_{}, estop_btn_{};
  bool joy_received_{false};
  Clock::time_point last_joy_time_{};
  double latest_vx_{0.0}, latest_vy_{0.0}, latest_wz_{0.0};

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr posture_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr estop_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joy_sub_;
  rclcpp::TimerBase::SharedPtr cmd_timer_;
};

}  // namespace dog_teleop

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<dog_teleop::DogTeleopNode>());
  rclcpp::shutdown();
  return 0;
}
