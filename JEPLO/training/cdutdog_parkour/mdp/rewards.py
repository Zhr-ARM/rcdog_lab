"""入口和离场按实际支撑区域切换平地奖励，越障时放开姿态和步态约束。"""

import torch

WAYPOINT_REWARD = 0.1
STONE_WAYPOINT_REWARD = 0.025  # 每根桩另奖首踩 0.06、中心边距最多 0.08、后脚跟随最多 0.06
STONE_MARGIN = 0.08  # 距真实桩边 8 cm（20 cm 桩距中心 <= 2 cm）才满分，全程保持向中心收敛梯度
STONE_EDGE_BAND = 0.05  # 距桩边 < 5 cm 施加连续近边软罚（中心 10x10 cm 核心安全区零罚）
STONE_EDGE_PENALTY = 1.5  # 每足近边二次软罚率（1/s），随课程 stone_blend 渐进启用
TERMINATION_PENALTY = -1.0


class StoneLandings:
    """只供奖励使用。记录每侧前脚的首次安全落点，每根桩最多奖励一次后脚跟随。"""

    def __init__(self, n, device):
        self.front_xy = torch.zeros(n, 2, 6, 2, device=device)
        self.front_safe = torch.zeros(n, 2, 6, dtype=torch.bool, device=device)
        self.rear_down = torch.zeros_like(self.front_safe)
        self.followed = torch.zeros(n, 6, dtype=torch.bool, device=device)

    def reset(self, ids):
        self.front_safe[ids] = self.rear_down[ids] = self.followed[ids] = False
        self.front_xy[ids] = 0

    def reward(self, tile, points, support, new_hits, substep_dt: float = 0.0):
        # 两个平台不计分。足序为左前、右前、左后、右后，按足和桩分别汇总真实触点。
        contact = support[..., 1:7] & tile.stones[:, None, None, None]
        down = contact.any(2)
        x, y = points[..., 0:1], points[..., 1:2]
        x0, y0, x1, y1 = tile.rect[:, None, None, 1:7].unbind(-1)
        dx = torch.minimum(x - x0, x1 - x)
        dy = torch.minimum(y - y0, y1 - y)
        margin = torch.minimum(dx, dy).masked_fill_(~contact, STONE_MARGIN).amin(2)
        safety = (margin / STONE_MARGIN).clamp(0, 1)
        first = tile.stones[:, None] & new_hits[:, 1:7]
        # 同一桩首次落脚只发一次，边距随地形课程逐步启用。
        quality = 1 - tile.stone_blend[:, None] * (1 - safety.amin(1))
        base = ((0.06 + 0.08 * quality) * first).sum(1)

        # 仅匹配此前已安全支撑过的同侧前脚（距边 >= 5 cm）。落点相距 3 cm 内满分，11 cm 外不给分。
        weights = contact.transpose(2, 3).float()
        xy = (weights @ points[..., :2].nan_to_num()) / weights.sum(-1, keepdim=True).clamp_min(1)
        rear = down[:, 2:]
        landing = rear & ~self.rear_down & self.front_safe
        distance = (xy[:, 2:] - self.front_xy).norm(dim=-1)
        match = ((0.11 - distance) / 0.08).clamp(0, 1) * safety[:, 2:]
        score = match.masked_fill(~landing, 0).amax(1).masked_fill(self.followed, 0)
        self.followed |= landing.any(1)
        self.rear_down.copy_(rear)
        safe = down[:, :2] & (margin[:, :2] >= STONE_EDGE_BAND) & ~self.front_safe
        self.front_xy = torch.where(safe[..., None], xy[:, :2], self.front_xy)
        self.front_safe |= safe

        # 全足持续近边软罚：覆盖前/后/换步脚，凡触点距桩边 < 5 cm 均按二次方持续扣分，引导踩向桩心。
        edge_pen = 0.0
        if substep_dt > 0.0:
            foot_margin = margin.masked_fill(~down, STONE_EDGE_BAND).amin(2)
            edge_err = ((STONE_EDGE_BAND - foot_margin) / STONE_EDGE_BAND).clamp(0, 1)
            edge_pen = STONE_EDGE_PENALTY * tile.stone_blend * edge_err.square().sum(1) * substep_dt
        return base + 0.06 * score.sum(1) - edge_pen


def lane_reward(tile, data, cmd, safe_progress, dt):
    """桥上允许偏离中心 3 cm，轮胎阵只在靠近外侧边界 15 cm 时约束机身。"""
    xy = data.root_pos_w[:, :2] - tile.origin[:, :2] - tile.start
    active = (tile.bridge | tile.tires) & (xy[:, 0] >= 0) & (xy[:, 0] <= tile.length)
    free = torch.where(tile.bridge, 0.03, tile.half - 0.15)
    offset = ((xy[:, 1].abs() - free) / (tile.half - free).clamp_min(0.01)).clamp(0, 1)
    # 两条赛道均沿世界 +X。只约束直行时的漂移，主动横移和转向时不限制纠偏。
    straight = (cmd[:, 0] > 0.1) & (cmd[:, 1:].abs() < 0.05).all(1)
    drift = data.root_com_lin_vel_w[:, 1].square().clamp_max(1.0)
    center_coef = torch.where(tile.bridge, 0.50, 0.25)
    penalty = (center_coef * offset.square() + 0.5 * drift * straight).masked_fill(~active, 0)
    return 0.1 * safe_progress - penalty * dt


class FlatFeet:
    """记录一次摆动。按实际足底算近地滑动，只在落地时结算净空和冲击。"""

    def __init__(self, env):
        self.dt = env.step_dt
        self.decay = 0.025 * env.cfg.flat_base_height_target
        self.air = env.actions.new_zeros((env.num_envs, 4))
        self.peak = torch.zeros_like(self.air)
        self.seen = torch.zeros_like(self.air, dtype=torch.bool)
        self.velocity = env.actions.new_zeros((env.num_envs, 4, 3))

    def reset(self, ids):
        self.air[ids] = self.peak[ids] = self.velocity[ids] = 0
        self.seen[ids] = False

    def measure(self, env, active):
        data, feet = env.robot.data, env.feet
        tile = env.tracker.tile
        # 用三个碰撞球最低点及该点的刚体速度，不能把足部连杆原点当作脚底。
        centers = env.observations.foot_centers(data, feet)
        bottom = centers[..., 2] - env.observations.radii
        z, index = bottom.min(dim=2)
        point = centers.gather(2, index[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
        point[..., 2] = z
        ground = tile.origin[:, 2] + torch.where(env.tracker.recovery > 0, tile.exit_height, tile.spawn[:, 2])
        clearance = (z - ground[:, None]).clamp_min(0)
        offset = point - data.body_com_pos_w[:, feet]
        velocity = data.body_com_lin_vel_w[:, feet] + torch.linalg.cross(data.body_ang_vel_w[:, feet], offset)
        return self.cost(clearance, velocity, env.tracker.support, env.commands.value, active)

    def cost(self, clearance, velocity, support, cmd, active):
        # 沿用原近地项的衰减尺度。每脚速度平方封顶，避免压制快速摆腿。
        speed_sq = velocity[..., :2].square().sum(-1).clamp_max(1)
        slide = (speed_sq * torch.exp(-clearance / self.decay)).sum(1)

        # 出生、刚进入恢复段时，先等每只脚形成第一次支撑，避免把下落误算成摆腿。
        self.seen = (self.seen | support) & active[:, None]
        swing = self.seen & ~support
        landing = support & (self.air >= 0.04) & active[:, None]
        speed = cmd[:, :2].norm(dim=1)
        # 0.3 / 0.5 m/s 分别对应 8 / 12 mm。足够高就不再加分，停车不要求抬脚。
        goal = (0.002 + 0.020 * speed[:, None]).clamp(0.006, 0.012)
        low = (1 - self.peak / goal).relu().square() * (speed[:, None] >= 0.1)
        # 用着地前的速度，接触求解后速度往往已接近零。只轻罚下砸、擦地。
        down = (-self.velocity[..., 2] - 0.65).relu()
        slip = (self.velocity[..., :2].norm(dim=2) - 0.40).relu()
        impact = (down.square() + slip.square()).clamp_max(1)
        cost = ((0.008 * low + 0.005 * impact) * landing).sum(1)
        self.air = (self.air + self.dt) * swing
        self.peak = torch.maximum(self.peak, clearance) * swing
        self.velocity.copy_(velocity)
        return slide, cost


def flat_posture(data, hips, cmd, stopped):
    """平地专用的连续奖励，外层统一乘控制步长。"""
    delta = data.joint_pos - data.default_joint_pos
    # 沿用 DreamWaQ 的静止判定，只看指令。平移和转向同时进入死区才约束全部关节。
    lin_still = cmd[:, :2].norm(dim=1) < 0.1
    ang_still = cmd[:, 2].abs() < 0.1
    stand_still = delta.abs().sum(1) * (lin_still & ang_still)
    hip_pos = delta[:, hips].square().sum(1)
    orientation = data.projected_gravity_b[:, :2].square().sum(1)
    vertical = data.root_lin_vel_b[:, 2].square()
    posture = -0.25 * stand_still - 0.5 * hip_pos - 2.0 * orientation - 2.0 * vertical
    # 直行时轻罚侧漂与偏航角速度，抑制单侧雷达质心与视野不对称带来的右偏。
    straight = (cmd[:, 0].abs() >= 0.1) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
    straight_drift = (
        data.root_com_lin_vel_b[:, 1].square().clamp_max(1.0)
        + 0.5 * data.root_ang_vel_b[:, 2].square().clamp_max(1.0)
    )
    # 留出刹车时间。只惩罚实际运动，允许四条腿用不同的力稳住机身。
    drift = data.root_com_lin_vel_b[:, :2].norm(dim=1)
    shake = data.root_ang_vel_b.norm(dim=1) + data.joint_vel.abs().mean(1)
    return posture - 0.5 * straight * straight_drift - stopped * (drift + 0.5 * shake).clamp_max(1.0)


def stance_asymmetry(data, feet):
    """在机身水平系比较左右脚的镜像位置，不限制站宽或朝向。"""
    xy = data.body_link_pos_w[:, feet, :2] - data.root_pos_w[:, None, :2]
    yaw = data.heading_w[:, None]
    c, s = yaw.cos(), yaw.sin()
    x = xy[..., 0] * c + xy[..., 1] * s
    y = xy[..., 1] * c - xy[..., 0] * s
    # 足序为左前、右前、左后、右后。允许 2 cm 误差，每秒最多扣 0.1。
    error = torch.hypot(x[:, ::2] - x[:, 1::2], y[:, ::2] + y[:, 1::2])
    return (error - 0.02).clamp(0, 0.10).mean(1)


def update_reward_weights(env):
    """重置时按官方每轮 24 个控制步的进度，更新竖直速度和机身高度权重。"""
    from go2_parkour.tasks.go2_loco_rewards import linear_schedule

    iteration = env.common_step_counter // 24
    weights = env.reward_weights
    for name in ("lin_vel_z_l2", "base_height_l2"):
        weights[name] = linear_schedule(
            iteration,
            weights[f"{name}_initial"],
            weights[f"{name}_final"],
            weights[f"{name}_start_iteration"],
            weights[f"{name}_end_iteration"],
        )


def compute_rewards(env):
    # 官方任务包会加载 Isaac Lab，延迟导入以便在 CPU 上独立测试比赛判定。
    from go2_parkour.tasks import go2_loco_rewards as go2

    data = env.robot.data
    cmd = env.commands.value
    cfg = env.cfg.rewards
    stopped = env.commands.still_steps * env.step_dt >= 0.5
    blend = env.tracker.recovery_weight
    if not env.cfg.flat_only:
        approach, parked = env.tracker.approach_weight(data.root_pos_w, stopped)
        blend = torch.maximum(blend, approach)
    # 高度和姿态共用一个权重。扫描无效时也按当前目标回退。
    target = cfg.base_height_target + blend * (env.cfg.flat_base_height_target - cfg.base_height_target)
    height = go2.base_height(data.root_pos_w, env.height_scanner_small.data.ray_hits_w, target)
    low, high = data.soft_joint_pos_limits.unbind(-1)
    excess = (low - data.joint_pos).relu() + (data.joint_pos - high).relu()
    # env.joints 已按髋、大腿、小腿排序，接触传感器则使用自己的刚体编号。
    hips, legs = env.joints[:4], env.joints[4:]
    contacts = env.contact.data.net_forces_w_history[:, :, env.leg_body_ids]

    # 接近和离场都平滑切换足端约束，障碍内部仍用官方项。
    slide, landing = env.flat_feet.measure(env, blend > 0)
    if not env.cfg.flat_only:
        original = go2.feet_regulation(
            data.body_pos_w[:, env.feet], data.root_pos_w, data.body_lin_vel_w[:, env.feet],
            height, env.cfg.sim.gravity, cfg.base_height_target,
        )
        slide = torch.lerp(original, slide, blend)

    rates = {
        "track_lin_vel_xy_exp": go2.track_lin_vel_xy_exp(cmd, data.root_com_lin_vel_b),
        "track_ang_vel_z_exp": go2.track_ang_vel_z_exp(cmd, data.root_ang_vel_b),
        # 平地的竖直速度和髋关节由 flat_posture 替代，避免重复惩罚。
        "lin_vel_z_l2": data.root_lin_vel_b[:, 2].square() * (1 - blend),
        "ang_vel_xy_l2": data.root_ang_vel_b[:, :2].square().sum(1),
        "joint_acc_l2": data.joint_acc.square().sum(1),
        "joint_power": (data.joint_vel * data.applied_torque).abs().sum(1),
        "joint_torques_l2": data.applied_torque.square().sum(1),
        # 墙/桩/沟/胎内部小网格高度扫描易受缝隙、孔洞和薄墙两侧地面干扰，仅在平地、接近和离场恢复段考核高度；
        # 桥和砖木坑内部保留 20% 轻约束，避免塌身同时不被边缘漏射误压。
        "base_height_l2": (height - target).square() * torch.where(
            env.tracker.tile.gap | env.tracker.tile.wall | env.tracker.tile.stones | env.tracker.tile.tires,
            blend,
            blend.clamp_min(0.2),
        ),
        "action_rate_l2": (env.actions - env.last_actions).square().sum(1),
        "action_smoothness_l2": go2.action_smoothness_l2(
            env.actions, env.last_actions, env.prev_prev_actions
        ),
        "undesired_contacts": go2.undesired_contacts(contacts, cfg.undesired_contact_threshold),
        "joint_pos_limits": excess.sum(1),
        "feet_regulation": slide,
        "hip_pos_penalty_l1": go2.hip_pos_penalty_l1(
            data.joint_pos[:, hips], data.default_joint_pos[:, hips], cmd
        ) * (1 - blend),
        "joint_pos_penalty_l1": go2.joint_pos_penalty_l1(
            data.joint_pos[:, legs], data.default_joint_pos[:, legs], cmd, data.root_lin_vel_b
        ),
    }
    reward = torch.zeros_like(height)
    for name, rate in rates.items():
        weight = env.reward_weights[name]
        if weight != 0.0:
            reward += rate * weight * env.step_dt
    reward += blend * (flat_posture(data, hips, cmd, stopped) * env.step_dt - landing)

    # 只有梅花桩重分配航点奖励。成功离场仍奖 0.1，事件分数不乘 dt。
    result = env._result
    if env.cfg.flat_only:
        flat_parked = stopped & env.tracker.support.all(1)
        reward -= flat_parked * stance_asymmetry(data, env.feet) * env.step_dt
    else:
        reward -= parked * stance_asymmetry(data, env.feet) * env.step_dt
        reward += lane_reward(env.tracker.tile, data, cmd, result.safe_progress, env.step_dt)
    waypoint = torch.where(env.tracker.tile.stones, STONE_WAYPOINT_REWARD, WAYPOINT_REWARD)
    reward += (
        waypoint * result.new_waypoints
        + result.stone_reward
        - result.bridge_edge_penalty
        + WAYPOINT_REWARD * result.success
    )
    return reward + TERMINATION_PENALTY * env.reset_terminated
