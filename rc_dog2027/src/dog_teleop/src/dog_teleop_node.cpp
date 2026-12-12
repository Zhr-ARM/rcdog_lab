#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <string>

#include <geometry_msgs/msg/vector3.hpp>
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
    const auto estop_topic = declare_parameter<std::string>("estop_topic", "/dog_motion/estop");

    toggle_btn_idx_ = static_cast<int>(declare_parameter<int>("toggle_button", 0));      // A
    lie_btn_idx_ = static_cast<int>(declare_parameter<int>("lie_button", 1));            // B
    kin_btn_idx_ = static_cast<int>(declare_parameter<int>("kinematic_button", 2));      // X
    stand_btn_idx_ = static_cast<int>(declare_parameter<int>("stand_button", 3));        // Y
    estop_btn_idx_ = static_cast<int>(declare_parameter<int>("estop_button", 5));        // RB

    fwd_axis_ = static_cast<int>(declare_parameter<int>("forward_axis", 1));
    lat_axis_ = static_cast<int>(declare_parameter<int>("lateral_axis", 0));
    turn_axis_ = static_cast<int>(declare_parameter<int>("turn_axis", 3));

    fwd_sign_ = declare_parameter<double>("forward_sign", 1.0);
    lat_sign_ = declare_parameter<double>("lateral_sign", -1.0);
    turn_sign_ = declare_parameter<double>("turn_sign", 1.0);
    deadzone_ = declare_parameter<double>("deadzone", 0.08);
    debounce_s_ = declare_parameter<double>("debounce_s", 0.30);

    posture_pub_ = create_publisher<std_msgs::msg::String>(posture_topic, rclcpp::QoS(1).reliable());
    axes_pub_ = create_publisher<geometry_msgs::msg::Vector3>("/dog_motion/joy_axes", rclcpp::QoS(1));
    estop_pub_ = create_publisher<std_msgs::msg::Bool>(estop_topic, rclcpp::QoS(1).reliable());

    joy_sub_ = create_subscription<sensor_msgs::msg::Joy>(
      joy_topic, rclcpp::QoS(10).reliable(),
      [this](const sensor_msgs::msg::Joy::SharedPtr msg) {on_joy(*msg);});

    RCLCPP_INFO(get_logger(),
      "Teleop ready: normalized /dog_motion/joy_axes, A=toggle/RL, B=lie, Y=stand, X=kinematic, RB=estop");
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
    if (idx < 0 || static_cast<std::size_t>(idx) >= msg.axes.size()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double raw = msg.axes[static_cast<std::size_t>(idx)];
    if (!std::isfinite(raw)) {return raw;}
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

    // A missing or malformed input must not unlock the controller as a centered stick.
    geometry_msgs::msg::Vector3 axes;
    axes.x = read_axis(msg, fwd_axis_) * fwd_sign_;
    axes.y = read_axis(msg, lat_axis_) * lat_sign_;
    axes.z = read_axis(msg, turn_axis_) * turn_sign_;
    if (std::isfinite(axes.x) && std::isfinite(axes.y) && std::isfinite(axes.z)) {
      axes_pub_->publish(axes);
    }
  }

  int toggle_btn_idx_{0}, lie_btn_idx_{1}, kin_btn_idx_{2}, stand_btn_idx_{3}, estop_btn_idx_{5};
  int fwd_axis_{1}, lat_axis_{0}, turn_axis_{3};
  double fwd_sign_{1.0}, lat_sign_{-1.0}, turn_sign_{1.0};
  double deadzone_{0.08}, debounce_s_{0.30};

  BtnState toggle_btn_{}, lie_btn_{}, kin_btn_{}, stand_btn_{}, estop_btn_{};

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr posture_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Vector3>::SharedPtr axes_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr estop_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joy_sub_;
};

}  // namespace dog_teleop

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<dog_teleop::DogTeleopNode>());
  rclcpp::shutdown();
  return 0;
}
