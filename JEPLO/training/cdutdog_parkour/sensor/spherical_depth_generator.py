"""额鼻倒装 MID-360 深度图生成：原生行向末行丢点 + 轻量化局部遮挡增强，复用 JEPLO 球面投影。"""

import math

import isaaclab.utils.math as math_utils
import torch

from go2_parkour.sensor.spherical_depth_generator import SphericalDepthGenerator as BaseDepth


class SphericalDepthGenerator(BaseDepth):
    def __init__(self, scanner):
        cfg = scanner.cfg
        super().__init__(
            scanner=scanner, robot=None, num_envs=scanner.num_instances, device=scanner.device,
            num_stacked=cfg.num_stacked, update_freq=cfg.update_freq,
            noise_std=cfg.noise_std, bottom_dropout_fraction=cfg.bottom_dropout_fraction,
        )

        # 50 Hz 步级延迟队列：缓存最近 delay_max+1 拍的 7 扫聚合图，每回合按环境随机采样 20–60 ms（1–3 步）延迟。
        self._delay_min, self._delay_max = cfg.delay_steps_range
        self._step_agg = self._aggregated.new_ones(
            (self.num_envs, self._delay_max + 1, *self._aggregated.shape[1:])
        )
        self._delay_steps = torch.full((self.num_envs,), self._delay_min, dtype=torch.long, device=self.device)
        self._env_idx = torch.arange(self.num_envs, device=self.device)
        self._scan_ptr = 0
        self._agg_ptr = 0

        # 1 代表最大量程。保存策略历史深度帧（默认 2 帧，10 Hz 更新）。
        count = cfg.num_depth_stack + cfg.depth_delay
        self._frames = self._aggregated.new_ones((self.num_envs, count, *self._aggregated.shape[1:]))

    def _get_sensor_pose_w(self):
        data = self.scanner.data
        return data.pos_w, data.quat_w

    def _project_to_spherical_grid(self) -> torch.Tensor:
        """使用等宽 floor 分桶完整覆盖 [-7°,+52°] × [-60°,+60°]，避免 round() 截断 +50.8°～+52° 近场射线。"""
        pos_w, quat_w = self._get_sensor_pose_w()
        points_w = self.scanner.data.ray_hits_w

        points_b = math_utils.quat_apply_inverse(
            quat_w.unsqueeze(1).expand(-1, points_w.shape[1], -1),
            points_w - pos_w.unsqueeze(1),
        )

        r = torch.norm(points_b, dim=-1) + 1e-6
        valid_mask = torch.isfinite(r) & (r > 0.1)
        theta = torch.asin((points_b[:, :, 2] / r).clamp(-1.0, 1.0))
        phi = torch.atan2(points_b[:, :, 1], points_b[:, :, 0])

        valid_mask &= (theta >= self._theta_low) & (theta <= self._theta_high)
        valid_mask &= (phi >= self._phi_low) & (phi <= self._phi_high)

        theta_bins = torch.floor((theta - self._theta_low) / self._theta_res).long()
        phi_bins = torch.floor((phi - self._phi_low) / self._phi_res).long()
        theta_bins.clamp_(0, self.vertical_num_rays - 1)
        phi_bins.clamp_(0, self.horizontal_num_rays - 1)

        V, H = self.vertical_num_rays, self.horizontal_num_rays
        batch_idx = torch.arange(self.num_envs, device=self.device).unsqueeze(-1).expand(-1, points_w.shape[1])
        flat_idx = batch_idx * (V * H) + theta_bins * H + phi_bins

        grid = torch.full((self.num_envs * V * H,), self.max_distance, device=self.device)
        grid.scatter_reduce_(0, flat_idx[valid_mask], r[valid_mask], reduce="amin", include_self=True)
        return grid.view(self.num_envs, V, H)

    def _build_cage_mask(self, env_ids: torch.Tensor) -> None:
        """轻量化局部几何遮挡（0 或 1 个 4–10 px 小斑块），防止巨型黑块一整排抹掉 20 cm 梅花桩。"""
        V, H = self.vertical_num_rays, self.horizontal_num_rays
        n = env_ids.numel()
        active = torch.rand((n, 1, 1), device=self.device) < 0.5
        shape_type = torch.randint(0, 3, (n, 1, 1), device=self.device)

        cr = torch.rand((n, 1, 1), device=self.device) * V
        cc = torch.rand((n, 1, 1), device=self.device) * H
        theta = torch.rand((n, 1, 1), device=self.device) * (2.0 * math.pi)
        cos_t, sin_t = torch.cos(theta), torch.sin(theta)

        dr = self._grid_r[None] - cr
        dc = self._grid_c[None] - cc
        u = cos_t * dc + sin_t * dr
        v = -sin_t * dc + cos_t * dr

        radius = torch.rand((n, 1, 1), device=self.device) * 1.5 + 2.0  # r in [2.0, 3.5] px
        sphere_mask = (u * u + v * v) <= radius * radius

        length = torch.rand((n, 1, 1), device=self.device) * 6.0 + 4.0  # [4, 10] px
        width = torch.rand((n, 1, 1), device=self.device) * 3.0 + 2.5   # [2.5, 5.5] px
        rect_mask = (u.abs() <= length * 0.5) & (v.abs() <= width * 0.5)

        side = torch.rand((n, 1, 1), device=self.device) * 3.0 + 3.0    # [3, 6] px
        sq_mask = (u.abs() <= side * 0.5) & (v.abs() <= side * 0.5)

        mask = torch.where(shape_type == 0, sphere_mask, torch.where(shape_type == 1, rect_mask, sq_mask))
        self._cage_mask[env_ids] = mask & active

    def reset(self, env_ids):
        super().reset(env_ids)
        self._step_agg[env_ids] = 1.0
        self._frames[env_ids] = 1.0
        self._delay_steps[env_ids] = torch.randint(
            self._delay_min, self._delay_max + 1, self._delay_steps[env_ids].shape, device=self.device
        )
        levels = torch.empty_like(self._occlusion_level[env_ids])
        self.set_occlusion_level(env_ids, levels.uniform_(*self.scanner.cfg.occlusion_range))

    def update(self, step_counter: int) -> torch.Tensor:
        """每个控制步调用一次，返回从旧到新的策略输入，默认形状为 [N, 2, 25, 60]。"""
        # 原地环形缓冲写入，避免每步 torch.cat 重复拷贝 270 MB 显存，数值与队列完全等价。
        scan = self._project_to_spherical_grid()
        scan = self._process_scan(scan)
        self.hist_scans[:, self._scan_ptr] = scan
        self._scan_ptr = (self._scan_ptr + 1) % self.num_stacked
        curr_agg = self.hist_scans.amin(dim=1)
        self._step_agg[:, self._agg_ptr] = curr_agg
        if step_counter % self.update_freq == 0:
            # 按各环境采样的步级延迟（20–60 ms）取出对应的 7 扫聚合图，再统一叠加单次遮挡增强。
            slot = (self._agg_ptr - self._delay_steps) % (self._delay_max + 1)
            self._aggregated = self._step_agg[self._env_idx, slot]
            image = super().get_depth_image()
            self._frames = torch.cat((self._frames[:, 1:], image[:, None]), dim=1)
        self._agg_ptr = (self._agg_ptr + 1) % (self._delay_max + 1)
        return self._frames[:, :self.scanner.cfg.num_depth_stack]

    def get_depth_image(self) -> torch.Tensor:
        """读取最新一张深度图，尚未施加策略延迟。"""
        return self._frames[:, -1]
