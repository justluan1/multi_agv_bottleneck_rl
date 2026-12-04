"""Gymnasium 3D MuJoCo environment for Multi-AGV Bottleneck Control with Wheel Slip."""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from envs.mjcf_generator import ArenaSpec, build_warehouse_mjcf


def _wrap_angle(angle_rad: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def _quat_to_yaw(quat: np.ndarray) -> float:
    """Extract yaw angle (rad) from MuJoCo [w, x, y, z] quaternion."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


class DifferentialAGVBottleneckEnv(gym.Env):
    """3D MuJoCo Multi-AGV environment featuring a narrow bottleneck, slip pads, and UWB reset."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    WHEEL_RADIUS = 0.090
    TRACK_WIDTH = 0.430

    def __init__(
        self,
        render_mode: Optional[str] = None,
        cam_width: int = 84,
        cam_height: int = 84,
        showcase_width: int = 1280,
        showcase_height: int = 720,
        max_episode_steps: int = 650,
        frame_skip: int = 10,
        sim_timestep: float = 0.005,
        max_wheel_omega: float = 18.0,
        max_du_per_step: float = 0.18,
        ego_mass_range: Tuple[float, float] = (15.0, 60.0),
        slip_friction_range: Tuple[float, float] = (0.15, 0.25),
        normal_friction: float = 0.85,
        corridor_half_width: float = 1.225,
        bottleneck_half_length: float = 3.35,
        render_camera: str = "overhead_cam",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.cam_width = int(cam_width)
        self.cam_height = int(cam_height)
        self.showcase_width = int(showcase_width)
        self.showcase_height = int(showcase_height)
        self.max_episode_steps = int(max_episode_steps)
        self.frame_skip = int(frame_skip)
        self.sim_timestep = float(sim_timestep)
        self.dt = self.frame_skip * self.sim_timestep
        self.max_wheel_omega = float(max_wheel_omega)
        self.max_du_per_step = float(max_du_per_step)
        self.ego_mass_range = ego_mass_range
        self.slip_friction_range = slip_friction_range
        self.normal_friction = normal_friction
        self.corridor_half_width = float(corridor_half_width)
        self.bottleneck_half_length = float(bottleneck_half_length)
        self.render_camera = render_camera

        self._rng = np.random.default_rng(seed)

        self.spec_cfg = ArenaSpec(
            corridor_half_width=self.corridor_half_width,
            bottleneck_half_length=self.bottleneck_half_length,
            sim_timestep=self.sim_timestep,
            normal_friction=self.normal_friction,
            slip_friction=float(np.mean(self.slip_friction_range)),
            ego_mass=30.0,
        )
        off_w = self.showcase_width if render_mode == "rgb_array" else self.cam_width
        off_h = self.showcase_height if render_mode == "rgb_array" else self.cam_height
        xml_str = build_warehouse_mjcf(self.spec_cfg, offwidth=off_w, offheight=off_h)
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)

        # Cache MuJoCo IDs and base inertial templates for fast in-memory domain randomization
        self._cache_mujoco_handles()

        # Observation: 84x84x3 uint8 overhead RGB + 29-dim float32 kinematic/odometry state
        self.observation_space = spaces.Dict(
            {
                "overhead_cam": spaces.Box(
                    low=0, high=255, shape=(self.cam_height, self.cam_width, 3), dtype=np.uint8
                ),
                "state_vec": spaces.Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self._obs_renderer: Optional[mujoco.Renderer] = None
        self._showcase_renderer: Optional[mujoco.Renderer] = None
        self._viewer = None

        # Episode state variables
        self._step_count = 0
        self._goal_pos = np.array([5.6, 0.0], dtype=np.float64)
        self._goal_yaw = 0.0
        self._odom_pose = np.zeros(3, dtype=np.float64)
        self._prev_u = np.zeros(2, dtype=np.float64)
        self.prev_exec_action = np.zeros(2, dtype=np.float64)
        self._prev_dist = 0.0
        self._passed_center = False
        self._passed_bottleneck = False
        self._current_ego_mass = 30.0
        self._current_slip_mu = 0.18
        self._peer_targets = [
            np.array([-5.5, 0.45]),
            np.array([0.45, 5.5]),
            np.array([-0.45, -5.5]),
        ]
        self._peer_speeds = [0.85, 0.75, 0.75]
        self._peer_release_times = [0.0, 3.0, 6.0]

    def _cache_mujoco_handles(self) -> None:
        """Cache body, joint, actuator, geom, and contact pair IDs for fast runtime updates."""
        self._body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"agv_{i}") for i in range(4)]
        self._free_qpos_adr = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"agv_{i}_free")]
            for i in range(4)
        ]
        self._free_dof_adr = [
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"agv_{i}_free")]
            for i in range(4)
        ]
        self._wheel_qpos_adr = [
            (
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"agv_{i}_joint_l")],
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"agv_{i}_joint_r")],
            )
            for i in range(4)
        ]
        self._wheel_dof_adr = [
            (
                self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"agv_{i}_joint_l")],
                self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"agv_{i}_joint_r")],
            )
            for i in range(4)
        ]
        self._act_ids = [
            (
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"agv_{i}_act_l"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"agv_{i}_act_r"),
            )
            for i in range(4)
        ]

        self._base_ego_mass = float(self.model.body_mass[self._body_ids[0]])
        self._base_ego_inertia = self.model.body_inertia[self._body_ids[0]].copy()

        self._goal_pad_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "goal_pad")
        self._slip_west_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "slip_zone_west")
        self._slip_east_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "slip_zone_east")
        self._chase_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "chase_cam")

        self._ego_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            for gname in ("agv_0_chassis", "agv_0_geom_wl", "agv_0_geom_wr")
        }
        obstacle_names = [
            "wall_north", "wall_south", "wall_east", "wall_west",
            "pillar_ne", "pillar_nw", "pillar_se", "pillar_sw",
        ]
        for pid in range(1, 4):
            obstacle_names.extend([f"agv_{pid}_chassis", f"agv_{pid}_geom_wl", f"agv_{pid}_geom_wr"])
        self._obstacle_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            for gname in obstacle_names
        }

    def _get_agv_pose(self, idx: int) -> Tuple[float, float, float]:
        """Return (x, y, yaw_rad) for AGV index idx."""
        adr = self._free_qpos_adr[idx]
        x = float(self.data.qpos[adr])
        y = float(self.data.qpos[adr + 1])
        yaw = _quat_to_yaw(self.data.qpos[adr + 3 : adr + 7])
        return x, y, yaw

    def _get_agv_body_vel(self, idx: int) -> Tuple[float, float, float]:
        """Return (vx_world, vy_world, yaw_rate) for AGV index idx."""
        dadr = self._free_dof_adr[idx]
        return (
            float(self.data.qvel[dadr]),
            float(self.data.qvel[dadr + 1]),
            float(self.data.qvel[dadr + 5]),
        )

    def _set_agv_pose(self, idx: int, x: float, y: float, yaw_rad: float) -> None:
        """Set planar pose of AGV freejoint at nominal wheel-contact height."""
        adr = self._free_qpos_adr[idx]
        self.data.qpos[adr] = x
        self.data.qpos[adr + 1] = y
        self.data.qpos[adr + 2] = 0.090
        half = 0.5 * yaw_rad
        self.data.qpos[adr + 3] = np.cos(half)
        self.data.qpos[adr + 4] = 0.0
        self.data.qpos[adr + 5] = 0.0
        self.data.qpos[adr + 6] = np.sin(half)

    def _apply_domain_randomization(self) -> None:
        """Randomize Ego payload mass and low-friction slip pads in-memory."""
        self._current_ego_mass = float(self._rng.uniform(*self.ego_mass_range))
        chassis_mass = max(10.0, self._current_ego_mass - 3.0)
        ratio = chassis_mass / self._base_ego_mass
        ego_bid = self._body_ids[0]
        self.model.body_mass[ego_bid] = chassis_mass
        self.model.body_inertia[ego_bid] = self._base_ego_inertia * ratio
        mujoco.mj_setConst(self.model, self.data)

        self._current_slip_mu = float(self._rng.uniform(*self.slip_friction_range))
        self.model.geom_friction[self._slip_west_gid, 0] = self._current_slip_mu
        self.model.geom_friction[self._slip_east_gid, 0] = self._current_slip_mu
        self.model.pair_friction[:, 0] = self._current_slip_mu
        self.model.pair_friction[:, 1] = self._current_slip_mu

    def _in_slip_zone(self, x: float, y: float) -> bool:
        """Check whether (x, y) lies inside either low-friction slip pad."""
        if abs(y) > self.corridor_half_width - 0.03:
            return False
        return (-4.40 <= x <= -1.30) or (0.30 <= x <= 3.20)

    def _in_anchor_zone(self, x: float, y: float) -> bool:
        """Check whether (x, y) lies inside the central UWB bottleneck anchor zone."""
        return (-1.22 <= x <= 0.22) and (abs(y) <= self.corridor_half_width - 0.03)

    def _compute_peer_wheel_cmds(self) -> np.ndarray:
        """Decentralized Pure Pursuit + yield control for the 3 peer AGVs."""
        poses = [self._get_agv_pose(i) for i in range(4)]
        cmds = np.zeros((3, 2), dtype=np.float64)

        sim_time_s = self._step_count * self.dt
        for p_idx in range(3):
            if sim_time_s < self._peer_release_times[p_idx]:
                continue
            agv_i = p_idx + 1
            px, py, pyaw = poses[agv_i]
            tx, ty = self._peer_targets[p_idx]

            # Bounce/reverse patrol if peer reaches end of its corridor
            dist_t = float(np.hypot(tx - px, ty - py))
            if dist_t < 0.7:
                if p_idx == 0:
                    tx = 5.8 if tx < 0 else -5.8
                elif p_idx == 1:
                    ty = -5.8 if ty > 0 else 5.8
                else:
                    ty = 5.8 if ty < 0 else -5.8
                self._peer_targets[p_idx] = np.array([tx, ty])

            desired_yaw = float(np.arctan2(ty - py, tx - px))
            yaw_err = _wrap_angle(desired_yaw - pyaw)

            # Check forward clearance to all other AGVs for courteous yielding
            v_des = self._peer_speeds[p_idx]
            for j, (ox, oy, _) in enumerate(poses):
                if j == agv_i:
                    continue
                dx, dy = ox - px, oy - py
                d = float(np.hypot(dx, dy))
                rel_ang = abs(_wrap_angle(float(np.arctan2(dy, dx)) - pyaw))
                if d < 1.35 and rel_ang < np.deg2rad(42.0):
                    v_des = 0.0 if d < 0.90 else 0.35 * v_des
                    break

            omega_body = np.clip(2.4 * yaw_err, -2.5, 2.5)
            wl = (v_des - 0.5 * self.TRACK_WIDTH * omega_body) / self.WHEEL_RADIUS
            wr = (v_des + 0.5 * self.TRACK_WIDTH * omega_body) / self.WHEEL_RADIUS
            cmds[p_idx, 0] = np.clip(wl, -self.max_wheel_omega, self.max_wheel_omega)
            cmds[p_idx, 1] = np.clip(wr, -self.max_wheel_omega, self.max_wheel_omega)

        return cmds

    def _update_odometry(self, x_true: float, y_true: float, psi_true: float) -> None:
        """Integrate wheel encoders and reset drift inside the UWB bottleneck anchor zone."""
        wl_adr, wr_adr = self._wheel_dof_adr[0]
        omega_l = float(self.data.qvel[wl_adr])
        omega_r = float(self.data.qvel[wr_adr])

        v_enc = 0.5 * self.WHEEL_RADIUS * (omega_l + omega_r)
        w_enc = (self.WHEEL_RADIUS / self.TRACK_WIDTH) * (omega_r - omega_l)

        # In low-friction slip zones, wheel encoder speed slightly over-reports & drifts in heading
        if self._in_slip_zone(x_true, y_true):
            vx_w, vy_w, _ = self._get_agv_body_vel(0)
            v_body = np.hypot(vx_w, vy_w)
            slip_mag = abs(v_enc - v_body)
            v_enc *= float(1.0 + 0.05 * np.sign(v_enc) + self._rng.normal(0.0, 0.02 + 0.04 * slip_mag))
            w_enc += float(self._rng.normal(0.0, 0.025 + 0.05 * slip_mag))
        else:
            v_enc += float(self._rng.normal(0.0, 0.004))
            w_enc += float(self._rng.normal(0.0, 0.006))

        self._odom_pose[0] += v_enc * np.cos(self._odom_pose[2]) * self.dt
        self._odom_pose[1] += v_enc * np.sin(self._odom_pose[2]) * self.dt
        self._odom_pose[2] = _wrap_angle(self._odom_pose[2] + w_enc * self.dt)

        if self._in_anchor_zone(x_true, y_true):
            self._odom_pose[0] = x_true + float(self._rng.normal(0.0, 0.010))
            self._odom_pose[1] = y_true + float(self._rng.normal(0.0, 0.010))
            self._odom_pose[2] = _wrap_angle(psi_true + float(self._rng.normal(0.0, 0.008)))

    def _next_waypoint(self, x: float, y: float) -> Tuple[float, float]:
        """Return active lookahead waypoint guiding Ego through the bottleneck to goal."""
        if x < -2.6:
            return (-2.0, 0.0)
        if x < 2.8:
            return (3.6, 0.0)
        return (float(self._goal_pos[0]), float(self._goal_pos[1]))

    def _compute_cross_track_error(self, x: float, y: float) -> float:
        """Signed lateral deviation from nominal centerline path to goal."""
        if x <= 3.0:
            return float(y)
        # Linear ramp from y=0 at x=3.0 to goal_y at goal_x
        denom = max(0.5, float(self._goal_pos[0]) - 3.0)
        t = np.clip((x - 3.0) / denom, 0.0, 1.0)
        ref_y = t * float(self._goal_pos[1])
        return float(y - ref_y)

    def _check_ego_collision(self) -> bool:
        """Check MuJoCo active contacts between Ego-AGV and any wall/pillar/peer AGV."""
        for idx in range(self.data.ncon):
            con = self.data.contact[idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self._ego_geom_ids and g2 in self._obstacle_geom_ids) or (
                g2 in self._ego_geom_ids and g1 in self._obstacle_geom_ids
            ):
                return True
        return False

    def _render_overhead_obs(self) -> np.ndarray:
        """Render 84x84x3 uint8 RGB overhead camera frame."""
        if self._obs_renderer is None:
            self._obs_renderer = mujoco.Renderer(self.model, height=self.cam_height, width=self.cam_width)
            # Disable expensive shadow/reflection passes for tiny 84x84 RL observation frames
            self._obs_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self._obs_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self._obs_renderer.update_scene(self.data, camera="overhead_cam")
        frame = self._obs_renderer.render()
        return np.ascontiguousarray(frame, dtype=np.uint8)

    def _build_obs(self) -> Dict[str, np.ndarray]:
        """Construct Dict observation combining overhead RGB camera and 29-dim state vector."""
        x_true, y_true, psi_true = self._get_agv_pose(0)
        ox, oy, opsi = float(self._odom_pose[0]), float(self._odom_pose[1]), float(self._odom_pose[2])

        wl_adr, wr_adr = self._wheel_dof_adr[0]
        v_odom = 0.5 * self.WHEEL_RADIUS * float(self.data.qvel[wl_adr] + self.data.qvel[wr_adr])
        w_odom = (self.WHEEL_RADIUS / self.TRACK_WIDTH) * float(self.data.qvel[wr_adr] - self.data.qvel[wl_adr])
        vx_w, vy_w, _ = self._get_agv_body_vel(0)
        v_body = float(np.hypot(vx_w, vy_w))

        wx, wy = self._next_waypoint(ox, oy)
        dx_w, dy_w = wx - ox, wy - oy
        c_p, s_p = np.cos(opsi), np.sin(opsi)
        dx_body = c_p * dx_w + s_p * dy_w
        dy_body = -s_p * dx_w + c_p * dy_w
        dist_goal = float(np.hypot(self._goal_pos[0] - ox, self._goal_pos[1] - oy))
        head_err = _wrap_angle(float(np.arctan2(dy_w, dx_w)) - opsi)
        cte = self._compute_cross_track_error(ox, oy)

        in_anchor = 1.0 if self._in_anchor_zone(x_true, y_true) else 0.0
        slip_indicator = float(np.clip(abs(v_odom - v_body), 0.0, 3.0))

        # Relative positions & velocities of the 3 peer AGVs in Ego's odometry body frame
        peer_feats = []
        for pid in range(1, 4):
            px, py, _ = self._get_agv_pose(pid)
            pvx, pvy, _ = self._get_agv_body_vel(pid)
            rdx = px - ox
            rdy = py - oy
            bx = c_p * rdx + s_p * rdy
            by = -s_p * rdx + c_p * rdy
            bvx = c_p * (pvx - vx_w) + s_p * (pvy - vy_w)
            bvy = -s_p * (pvx - vx_w) + c_p * (pvy - vy_w)
            peer_feats.extend([bx / 8.0, by / 8.0, bvx / 2.0, bvy / 2.0])

        state_vec = np.array(
            [
                ox / 8.0,
                oy / 8.0,
                np.sin(opsi),
                np.cos(opsi),
                v_odom / 2.0,
                w_odom / 4.0,
                dx_body / 8.0,
                dy_body / 8.0,
                dist_goal / 16.0,
                np.sin(head_err),
                np.cos(head_err),
                cte / 4.0,
                np.clip((ox + 6.0) / 12.0, 0.0, 1.0),
                in_anchor,
                slip_indicator,
                *peer_feats,
                float(self._prev_u[0]),
                float(self._prev_u[1]),
            ],
            dtype=np.float32,
        )
        return {
            "overhead_cam": self._render_overhead_obs(),
            "state_vec": state_vec,
        }

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._apply_domain_randomization()
        mujoco.mj_resetData(self.model, self.data)

        # Randomize Ego start & East goal closer to bottleneck exit (4.4 - 5.4 m)
        ego_x = float(self._rng.uniform(-6.2, -4.9))
        ego_y = float(self._rng.uniform(-1.1, 1.1))
        ego_yaw = float(np.deg2rad(self._rng.uniform(-16.0, 16.0)))
        self._goal_pos = np.array(
            [float(self._rng.uniform(4.4, 5.4)), float(self._rng.uniform(-0.65, 0.65))],
            dtype=np.float64,
        )
        self.model.geom_pos[self._goal_pad_gid, :2] = self._goal_pos

        self._set_agv_pose(0, ego_x, ego_y, ego_yaw)

        # Randomize 3 peer AGVs with staggered 2.5 - 4.0s release phases to avoid simultaneous deadlock
        p1_x = float(self._rng.uniform(5.2, 6.6))
        p1_y = float(self._rng.uniform(-0.55, 0.65))
        self._set_agv_pose(1, p1_x, p1_y, np.pi)
        self._peer_targets[0] = np.array([-5.6, float(self._rng.choice([-0.55, 0.55]))])

        p2_x = float(self._rng.uniform(-0.55, 0.55))
        p2_y = float(self._rng.uniform(-6.2, -3.8))
        self._set_agv_pose(2, p2_x, p2_y, 0.5 * np.pi)
        self._peer_targets[1] = np.array([float(self._rng.uniform(-0.45, 0.45)), 5.8])

        p3_x = float(self._rng.uniform(-0.55, 0.55))
        p3_y = float(self._rng.uniform(3.8, 6.2))
        self._set_agv_pose(3, p3_x, p3_y, -0.5 * np.pi)
        self._peer_targets[2] = np.array([float(self._rng.uniform(-0.45, 0.45)), -5.8])

        self._peer_speeds = [
            float(self._rng.uniform(0.70, 1.00)),
            float(self._rng.uniform(0.65, 0.95)),
            float(self._rng.uniform(0.65, 0.95)),
        ]
        stagger = np.array(
            [0.0, float(self._rng.uniform(2.5, 3.8)), float(self._rng.uniform(5.5, 7.6))],
            dtype=np.float64,
        )
        self._rng.shuffle(stagger)
        self._peer_release_times = [float(x) for x in stagger]

        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._prev_u[:] = 0.0
        self.prev_exec_action[:] = 0.0
        self._odom_pose = np.array([ego_x, ego_y, ego_yaw], dtype=np.float64)
        self._prev_dist = float(np.hypot(self._goal_pos[0] - ego_x, self._goal_pos[1] - ego_y))
        self._passed_center = False
        self._passed_bottleneck = False

        obs = self._build_obs()
        info = {
            "x_true": ego_x,
            "y_true": ego_y,
            "yaw_true": ego_yaw,
            "odom_drift": 0.0,
            "ego_mass": self._current_ego_mass,
            "slip_mu": self._current_slip_mu,
            "goal_pos": self._goal_pos.copy(),
        }
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        raw_u = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        # EMA low-pass filter + slew-rate limiter (motor inertia & chattering suppression)
        u_ema = 0.42 * raw_u + 0.58 * self.prev_exec_action
        du = np.clip(u_ema - self.prev_exec_action, -self.max_du_per_step, self.max_du_per_step)
        u_applied = np.clip(self.prev_exec_action + du, -1.0, 1.0)
        self.prev_exec_action = u_applied.copy()

        ego_act_l, ego_act_r = self._act_ids[0]
        self.data.ctrl[ego_act_l] = u_applied[0] * self.max_wheel_omega
        self.data.ctrl[ego_act_r] = u_applied[1] * self.max_wheel_omega

        peer_cmds = self._compute_peer_wheel_cmds()
        for p_idx in range(3):
            al, ar = self._act_ids[p_idx + 1]
            self.data.ctrl[al] = peer_cmds[p_idx, 0]
            self.data.ctrl[ar] = peer_cmds[p_idx, 1]

        collision = False
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if self._check_ego_collision():
                collision = True
                break

        self._step_count += 1
        x_true, y_true, psi_true = self._get_agv_pose(0)
        vx_w, vy_w, yaw_rate = self._get_agv_body_vel(0)
        self._update_odometry(x_true, y_true, psi_true)

        dist_goal = float(np.hypot(self._goal_pos[0] - x_true, self._goal_pos[1] - y_true))
        goal_yaw_err = abs(_wrap_angle(self._goal_yaw - psi_true))
        wx, wy = self._next_waypoint(x_true, y_true)
        wp_yaw_err = abs(_wrap_angle(float(np.arctan2(wy - y_true, wx - x_true)) - psi_true))
        cte = self._compute_cross_track_error(x_true, y_true)
        odom_drift = float(np.hypot(self._odom_pose[0] - x_true, self._odom_pose[1] - y_true))

        # Distance to nearest peer AGV & forward blocking check (1.3 m yielding zone)
        c_t, s_t = np.cos(psi_true), np.sin(psi_true)
        min_peer_dist = 1e9
        peer_blocking = False
        for pid in range(1, 4):
            px, py, _ = self._get_agv_pose(pid)
            dx_p, dy_p = px - x_true, py - y_true
            d_p = float(np.hypot(dx_p, dy_p))
            min_peer_dist = min(min_peer_dist, d_p)
            bx_p = c_t * dx_p + s_t * dy_p
            by_p = -s_t * dx_p + c_t * dy_p
            if bx_p > -0.15 and d_p <= 1.30 and abs(by_p) <= 0.85:
                peer_blocking = True
        if abs(x_true) <= 3.60 and min_peer_dist <= 1.30:
            peer_blocking = True

        # Control-theoretic reward shaping (safe, yielding & smooth navigation)
        progress_rew = 35.0 * (self._prev_dist - dist_goal)
        self._prev_dist = dist_goal

        bottleneck_bonus = 0.0
        if not self._passed_center and x_true > 0.30:
            self._passed_center = True
            bottleneck_bonus += 15.0
        if not self._passed_bottleneck and x_true > self.bottleneck_half_length:
            self._passed_bottleneck = True
            bottleneck_bonus += 25.0

        v_fwd = vx_w * c_t + vy_w * s_t
        v_body = float(np.hypot(vx_w, vy_w))
        stalling_pen = -0.15 if (v_fwd < 0.08 and not peer_blocking and dist_goal > 0.35) else 0.0

        # Actuator smoothness & peak power penalties against chattering / wheelspin
        du_vec = u_applied - self._prev_u
        smooth_pen = -2.50 * float(np.mean(du_vec ** 2)) - 0.05 * float(np.mean(u_applied ** 2))
        cte_pen = -0.15 * (cte ** 2)
        head_pen = -0.06 * (wp_yaw_err ** 2) if dist_goal > 0.45 else -0.15 * (goal_yaw_err ** 2)

        # Early braking quadratic safety buffer (< 0.85 m to corridor walls or peer AGVs)
        peer_surface_clear = max(0.0, min_peer_dist - 0.50)
        wall_clear = (
            max(0.0, self.corridor_half_width - 0.215 - abs(y_true))
            if abs(x_true) <= self.bottleneck_half_length + 0.35
            else max(0.0, 8.0 - 0.25 - max(abs(x_true), abs(y_true)))
        )
        d_min_obs = min(peer_surface_clear, wall_clear)
        prox_pen = -0.55 * (((0.85 - d_min_obs) / 0.85) ** 2) if d_min_obs < 0.85 else 0.0

        precision_shaping = (
            1.5 * np.exp(-dist_goal / 1.0) * max(0.0, np.cos(goal_yaw_err))
            if dist_goal < 2.5
            else 0.0
        )

        reward = (
            progress_rew
            + bottleneck_bonus
            + precision_shaping
            + smooth_pen
            + cte_pen
            + head_pen
            + prox_pen
            + stalling_pen
            - 0.10
        )

        strict_success = dist_goal < 0.08 and goal_yaw_err < np.deg2rad(8.0)
        loose_success = dist_goal < 0.30 and goal_yaw_err < np.deg2rad(20.0)

        terminated = False
        if collision:
            reward -= 240.0
            terminated = True
        elif strict_success:
            reward += 180.0
            terminated = True
        elif loose_success and v_body < 0.45:
            reward += 60.0
            terminated = True

        truncated = self._step_count >= self.max_episode_steps and not terminated
        self._prev_u = u_applied.copy()

        obs = self._build_obs()
        info = {
            "x_true": x_true,
            "y_true": y_true,
            "yaw_true": psi_true,
            "v_body": float(np.hypot(vx_w, vy_w)),
            "yaw_rate": yaw_rate,
            "dist_goal": dist_goal,
            "goal_yaw_err_deg": float(np.rad2deg(goal_yaw_err)),
            "cte": cte,
            "odom_drift": odom_drift,
            "in_slip_zone": self._in_slip_zone(x_true, y_true),
            "in_anchor_zone": self._in_anchor_zone(x_true, y_true),
            "passed_bottleneck": self._passed_bottleneck,
            "collision": collision,
            "success": strict_success or (loose_success and terminated),
            "strict_success": strict_success,
            "u_applied": u_applied.copy(),
            "du_norm": float(np.linalg.norm(du)),
            "min_peer_dist": min_peer_dist,
            "ego_mass": self._current_ego_mass,
            "slip_mu": self._current_slip_mu,
        }
        return obs, float(reward), terminated, truncated, info

    def _update_chase_camera(self) -> None:
        """Position chase_cam behind and above Ego-AGV for 3D showcase rendering."""
        ex, ey, eyaw = self._get_agv_pose(0)
        cam_x = ex - 3.2 * np.cos(eyaw) - 1.2 * np.sin(eyaw)
        cam_y = ey - 3.2 * np.sin(eyaw) + 1.2 * np.cos(eyaw)
        cam_z = 2.35
        self.model.cam_pos[self._chase_cam_id] = np.array([cam_x, cam_y, cam_z])

        forward = np.array([ex - cam_x, ey - cam_y, 0.20 - cam_z])
        forward /= np.linalg.norm(forward) + 1e-8
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right) + 1e-8
        up = np.cross(right, forward)
        # MuJoCo cam_mat0 stores camera axes as columns [right, up, -forward] flattened row-major
        rot = np.column_stack([right, up, -forward])
        # Convert rotation matrix to quaternion [w, x, y, z]
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, rot.ravel())
        self.model.cam_quat[self._chase_cam_id] = quat

    def render_camera_frame(self, camera_name: str = "overhead_cam", width: int = 1280, height: int = 720) -> np.ndarray:
        """Render high-resolution RGB frame from a specified MuJoCo camera."""
        if self._showcase_renderer is None or (
            self._showcase_renderer.width != width or self._showcase_renderer.height != height
        ):
            if self._showcase_renderer is not None:
                self._showcase_renderer.close()
            self._showcase_renderer = mujoco.Renderer(self.model, height=height, width=width)
        if camera_name == "chase_cam":
            self._update_chase_camera()
        self._showcase_renderer.update_scene(self.data, camera=camera_name)
        return np.ascontiguousarray(self._showcase_renderer.render(), dtype=np.uint8)

    def render(self):
        """Render frame in rgb_array or launch interactive MuJoCo passive viewer in human mode."""
        if self.render_mode == "rgb_array":
            return self.render_camera_frame(
                camera_name=self.render_camera,
                width=self.showcase_width,
                height=self.showcase_height,
            )
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            if self._viewer.is_running():
                self._viewer.sync()
        return None

    def close(self) -> None:
        if self._obs_renderer is not None:
            self._obs_renderer.close()
            self._obs_renderer = None
        if self._showcase_renderer is not None:
            self._showcase_renderer.close()
            self._showcase_renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
