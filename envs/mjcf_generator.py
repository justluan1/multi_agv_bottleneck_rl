"""Dynamic MuJoCo MJCF XML generator for the 3D Multi-AGV Bottleneck Warehouse."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ArenaSpec:
    """Geometric and physical specification of the 16m x 16m warehouse bottleneck."""

    arena_half_size: float = 8.0
    corridor_half_width: float = 1.225
    bottleneck_half_length: float = 3.35
    sim_timestep: float = 0.005
    normal_friction: float = 0.85
    slip_friction: float = 0.18
    ego_mass: float = 30.0
    peer_masses: Tuple[float, float, float] = (25.0, 30.0, 28.0)


def _agv_body_xml(
    idx: int,
    name: str,
    init_pos: Tuple[float, float],
    init_yaw_deg: float,
    mass: float,
    chassis_rgba: str,
    beacon_rgba: str,
    front_rgba: str,
) -> str:
    """Build XML for a single differential-drive 3D AGV with 2 drive wheels + 2 casters."""
    x, y = init_pos
    chassis_mass = max(10.0, mass - 3.0)
    return f"""
    <body name="{name}" pos="{x:.3f} {y:.3f} 0.090" euler="0 0 {init_yaw_deg:.2f}">
      <freejoint name="{name}_free"/>
      <geom name="{name}_chassis" type="box" pos="0 0 0.050" size="0.28 0.175 0.072"
            mass="{chassis_mass:.2f}" rgba="{chassis_rgba}" friction="0.4 0.01 0.001"/>
      <geom name="{name}_deck" type="box" pos="-0.02 0 0.132" size="0.18 0.14 0.015"
            contype="0" conaffinity="0" mass="0.2" rgba="0.22 0.24 0.28 1"/>
      <geom name="{name}_front_bar" type="box" pos="0.23 0 0.130" size="0.035 0.14 0.014"
            contype="0" conaffinity="0" mass="0.1" rgba="{front_rgba}"/>
      <geom name="{name}_beacon" type="cylinder" pos="0 0 0.162" size="0.075 0.018"
            contype="0" conaffinity="0" mass="0.1" rgba="{beacon_rgba}"/>
      <geom name="{name}_caster_f" type="sphere" pos="0.22 0 -0.047" size="0.040"
            condim="1" mass="0.3" rgba="0.15 0.15 0.15 1"/>
      <geom name="{name}_caster_r" type="sphere" pos="-0.22 0 -0.047" size="0.040"
            condim="1" mass="0.3" rgba="0.15 0.15 0.15 1"/>

      <body name="{name}_wheel_l" pos="0 0.215 0">
        <joint name="{name}_joint_l" type="hinge" axis="0 1 0" damping="0.08"/>
        <geom name="{name}_geom_wl" type="cylinder" size="0.090 0.025" euler="90 0 0"
              mass="1.1" rgba="0.12 0.12 0.14 1" friction="0.85 0.01 0.001"/>
        <geom name="{name}_hub_l" type="box" pos="0 0.026 0" size="0.045 0.003 0.012"
              contype="0" conaffinity="0" mass="0.01" rgba="0.85 0.85 0.85 1"/>
      </body>

      <body name="{name}_wheel_r" pos="0 -0.215 0">
        <joint name="{name}_joint_r" type="hinge" axis="0 1 0" damping="0.08"/>
        <geom name="{name}_geom_wr" type="cylinder" size="0.090 0.025" euler="90 0 0"
              mass="1.1" rgba="0.12 0.12 0.14 1" friction="0.85 0.01 0.001"/>
        <geom name="{name}_hub_r" type="box" pos="0 -0.026 0" size="0.045 0.003 0.012"
              contype="0" conaffinity="0" mass="0.01" rgba="0.85 0.85 0.85 1"/>
      </body>
    </body>"""


def build_warehouse_mjcf(
    spec: ArenaSpec,
    agv_starts: Tuple[Tuple[float, float, float], ...] = (
        (-5.8, 0.0, 0.0),
        (5.8, 0.2, 180.0),
        (0.2, -5.6, 90.0),
        (-0.2, 5.6, -90.0),
    ),
    goal_pos: Tuple[float, float] = (5.6, 0.0),
    offwidth: int = 84,
    offheight: int = 84,
) -> str:
    """Generate complete MJCF XML string for the 3D warehouse bottleneck scenario."""
    h = spec.arena_half_size
    wall_h = 0.42
    wall_t = 0.15

    # Corner divider blocks forming the central narrow cross-bottleneck:
    # Horizontal corridor: x in [-3.35, 3.35], y in [-1.225, 1.225] (width 2.45 m)
    # Cross corridor:      x in [-1.225, 1.225], y in [-8.0, 8.0]   (width 2.45 m)
    bx_center = 0.5 * (spec.corridor_half_width + spec.bottleneck_half_length)
    bx_half = 0.5 * (spec.bottleneck_half_length - spec.corridor_half_width)
    by_center = 2.65
    by_half = by_center - spec.corridor_half_width  # inner face sits at y = +/- corridor_half_width
    zone_half_w = spec.corridor_half_width - 0.050

    agv_styles = [
        ("agv_0", "0.10 0.45 0.90 1", "0.00 0.88 1.00 1", "1.00 0.88 0.10 1"),  # Ego (Blue + Cyan + Yellow)
        ("agv_1", "0.85 0.18 0.20 1", "1.00 0.40 0.40 1", "0.95 0.95 0.95 1"),  # Peer 1 (Red)
        ("agv_2", "0.92 0.50 0.12 1", "1.00 0.72 0.20 1", "0.95 0.95 0.95 1"),  # Peer 2 (Orange)
        ("agv_3", "0.58 0.24 0.78 1", "0.82 0.50 1.00 1", "0.95 0.95 0.95 1"),  # Peer 3 (Purple)
    ]

    bodies_xml = []
    actuators_xml = []
    contact_pairs_xml = []

    for idx, (name, c_rgba, b_rgba, f_rgba) in enumerate(agv_styles):
        sx, sy, syaw = agv_starts[idx]
        m = spec.ego_mass if idx == 0 else spec.peer_masses[idx - 1]
        bodies_xml.append(
            _agv_body_xml(idx, name, (sx, sy), syaw, m, c_rgba, b_rgba, f_rgba)
        )
        actuators_xml.append(
            f'    <velocity name="{name}_act_l" joint="{name}_joint_l" kv="8.0" ctrlrange="-20 20" forcerange="-28 28"/>'
        )
        actuators_xml.append(
            f'    <velocity name="{name}_act_r" joint="{name}_joint_r" kv="8.0" ctrlrange="-20 20" forcerange="-28 28"/>'
        )
        for slip_name in ("slip_zone_west", "slip_zone_east"):
            for wheel_geom in (f"{name}_geom_wl", f"{name}_geom_wr"):
                contact_pairs_xml.append(
                    f'    <pair geom1="{slip_name}" geom2="{wheel_geom}" '
                    f'friction="{spec.slip_friction:.3f} {spec.slip_friction:.3f} 0.005 0.0001 0.0001"/>'
                )

    gx, gy = goal_pos
    return f"""<mujoco model="multi_agv_bottleneck_3d">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="{spec.sim_timestep}" integrator="Euler" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="{offwidth}" offheight="{offheight}"/>
    <quality shadowsize="{1024 if offwidth >= 640 else 0}"/>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.2 0.2 0.2"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.86 0.88 0.90" rgb2="0.78 0.81 0.84"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="16 16" texuniform="true" reflectance="0.08"/>
    <material name="wall_mat" rgba="0.24 0.27 0.32 1"/>
    <material name="pillar_mat" rgba="0.30 0.33 0.38 1"/>
    <material name="slip_mat" rgba="0.16 0.74 0.94 0.72"/>
    <material name="anchor_mat" rgba="0.15 0.82 0.42 0.68"/>
    <material name="goal_mat" rgba="0.12 0.85 0.35 0.85"/>
  </asset>

  <worldbody>
    <light pos="0 0 12" dir="0 0 -1" directional="true" diffuse="0.85 0.85 0.85"/>
    <camera name="overhead_cam" pos="0 0 16.5" euler="0 0 0" fovy="54"/>
    <camera name="chase_cam" pos="-8.0 -4.5 4.2" xyaxes="0.5 -0.866 0 0.35 0.20 0.915" fovy="52"/>

    <!-- Warehouse Floor -->
    <geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1" material="floor_mat"
          friction="{spec.normal_friction:.3f} 0.005 0.0001"/>

    <!-- Low-friction Slip Zones (top at +0.0001m so drive wheels contact cleanly with zero curb) -->
    <geom name="slip_zone_west" type="box" pos="-2.85 0 -0.0049" size="1.55 {zone_half_w:.3f} 0.005"
          material="slip_mat" priority="1" friction="{spec.slip_friction:.3f} 0.005 0.0001"/>
    <geom name="slip_zone_east" type="box" pos="1.75 0 -0.0049" size="1.45 {zone_half_w:.3f} 0.005"
          material="slip_mat" priority="1" friction="{spec.slip_friction:.3f} 0.005 0.0001"/>

    <!-- Bottleneck UWB Anchor / Odometry Reset Zone (visual floor marker) -->
    <geom name="anchor_zone" type="box" pos="-0.50 0 -0.0048" size="0.72 {zone_half_w - 0.02:.3f} 0.005"
          contype="0" conaffinity="0" material="anchor_mat"/>

    <!-- Target Goal Pad -->
    <geom name="goal_pad" type="cylinder" pos="{gx:.3f} {gy:.3f} 0.002" size="0.32 0.002"
          contype="0" conaffinity="0" material="goal_mat"/>

    <!-- Outer Perimeter Walls -->
    <geom name="wall_north" type="box" pos="0 {h + wall_t:.2f} {wall_h:.2f}" size="{h + 2 * wall_t:.2f} {wall_t:.2f} {wall_h:.2f}" material="wall_mat"/>
    <geom name="wall_south" type="box" pos="0 {-h - wall_t:.2f} {wall_h:.2f}" size="{h + 2 * wall_t:.2f} {wall_t:.2f} {wall_h:.2f}" material="wall_mat"/>
    <geom name="wall_east"  type="box" pos="{h + wall_t:.2f} 0 {wall_h:.2f}" size="{wall_t:.2f} {h:.2f} {wall_h:.2f}" material="wall_mat"/>
    <geom name="wall_west"  type="box" pos="{-h - wall_t:.2f} 0 {wall_h:.2f}" size="{wall_t:.2f} {h:.2f} {wall_h:.2f}" material="wall_mat"/>

    <!-- 4 Corner Divider Blocks Forming the Bottleneck Cross-Corridor -->
    <geom name="pillar_ne" type="box" pos="{bx_center:.3f} {by_center:.3f} {wall_h:.2f}"
          size="{bx_half:.3f} {by_half:.3f} {wall_h:.2f}" material="pillar_mat"/>
    <geom name="pillar_nw" type="box" pos="{-bx_center:.3f} {by_center:.3f} {wall_h:.2f}"
          size="{bx_half:.3f} {by_half:.3f} {wall_h:.2f}" material="pillar_mat"/>
    <geom name="pillar_se" type="box" pos="{bx_center:.3f} {-by_center:.3f} {wall_h:.2f}"
          size="{bx_half:.3f} {by_half:.3f} {wall_h:.2f}" material="pillar_mat"/>
    <geom name="pillar_sw" type="box" pos="{-bx_center:.3f} {-by_center:.3f} {wall_h:.2f}"
          size="{bx_half:.3f} {by_half:.3f} {wall_h:.2f}" material="pillar_mat"/>

    <!-- 4 Differential-Drive 3D AGVs -->
{''.join(bodies_xml)}
  </worldbody>

  <contact>
{''.join(contact_pairs_xml)}
  </contact>

  <actuator>
{''.join(actuators_xml)}
  </actuator>
</mujoco>
"""
