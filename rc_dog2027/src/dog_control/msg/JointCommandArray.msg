# 固定顺序：FL、FR、RL、RR，每条腿依次 hip、thigh、calf。
# 所有量均为 URDF 关节侧；目标速度固定为零，由底层执行 PD。
float64[12] position  # 目标位置，rad
float64[12] p         # 位置增益，Nm/rad
float64[12] d         # 阻尼增益，Nm/(rad/s)
float64[12] torque_ff # 前馈力矩，Nm
