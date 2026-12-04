"""Classical Pure Pursuit + PID + Bottleneck Yielding Baseline Controller."""

from typing import Dict

import numpy as np


class PurePursuitPIDController:
    """Classical differential-drive controller operating on Ego's state_vec telemetry.

    Uses Pure Pursuit / heading PID toward the active waypoint, slows or yields
    when a peer AGV occupies the forward collision cone inside the bottleneck,
    and applies wheel-speed differential conversion into normalized [-1, 1] action.
    """

    def __init__(
        self,
        max_wheel_omega: float = 18.0,
        wheel_radius: float = 0.090,
        track_width: float = 0.430,
        kp_ang: float = 2.2,
        kd_ang: float = 0.08,
        cruise_speed: float = 0.95,
    ) -> None:
        self.max_wheel_omega = max_wheel_omega
        self.wheel_radius = wheel_radius
        self.track_width = track_width
        self.kp_ang = kp_ang
        self.kd_ang = kd_ang
        self.cruise_speed = cruise_speed
        self._prev_head_err = 0.0

    def reset(self) -> None:
        """Reset derivative memory between episodes."""
        self._prev_head_err = 0.0

    def predict(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Compute normalized (u_L, u_R) action in [-1, 1]^2 from Dict observation."""
        sv = np.asarray(obs["state_vec"], dtype=np.float64)
        # state_vec layout from DifferentialAGVBottleneckEnv:
        # [0..3]: x_odom/8, y_odom/8, sin(psi), cos(psi)
        # [4..5]: v_odom/2, w_odom/4
        # [6..10]: dx_body/8, dy_body/8, dist_goal/16, sin(head_err), cos(head_err)
        # [11..14]: cte/4, progress, in_anchor, slip_indicator
        # [15..26]: 3 peers * (bx/8, by/8, bvx/2, bvy/2)
        dist_goal = float(sv[8] * 16.0)
        head_err = float(np.arctan2(sv[9], sv[10]))
        slip_ind = float(sv[14])

        # PID angular velocity command
        d_err = head_err - self._prev_head_err
        self._prev_head_err = head_err
        omega_cmd = self.kp_ang * head_err + self.kd_ang * d_err
        omega_cmd = float(np.clip(omega_cmd, -3.2, 3.2))

        # Adaptive forward speed: slow on sharp turns, slip zones, and final approach
        v_cmd = self.cruise_speed * max(0.25, np.cos(min(abs(head_err), 1.4)))
        if slip_ind > 0.25:
            v_cmd *= 0.72
        if dist_goal < 1.2:
            v_cmd = min(v_cmd, max(0.18, 0.75 * dist_goal))

        # Bottleneck yielding rule using relative peer positions in body frame
        lateral_nudge = 0.0
        for pid in range(3):
            base = 15 + pid * 4
            bx = float(sv[base] * 8.0)
            by = float(sv[base + 1] * 8.0)
            dist_p = float(np.hypot(bx, by))
            if bx > -0.15 and dist_p < 1.85 and abs(by) < 0.85:
                if dist_p < 0.95:
                    v_cmd = min(v_cmd, 0.05)
                else:
                    v_cmd = min(v_cmd, 0.40)
                # Slight lane offset when oncoming peer is close, clamped inside corridor walls
                lateral_nudge = -0.35 if by >= 0.0 else 0.35
                y_odom = float(sv[1] * 8.0)
                if y_odom < -0.55:
                    lateral_nudge = max(0.0, lateral_nudge)
                elif y_odom > 0.55:
                    lateral_nudge = min(0.0, lateral_nudge)

        omega_cmd = float(np.clip(omega_cmd + lateral_nudge, -3.2, 3.2))

        wl = (v_cmd - 0.5 * self.track_width * omega_cmd) / self.wheel_radius
        wr = (v_cmd + 0.5 * self.track_width * omega_cmd) / self.wheel_radius
        u_l = float(np.clip(wl / self.max_wheel_omega, -1.0, 1.0))
        u_r = float(np.clip(wr / self.max_wheel_omega, -1.0, 1.0))
        return np.array([u_l, u_r], dtype=np.float32)
