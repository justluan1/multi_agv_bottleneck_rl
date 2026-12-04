"""Pure-NumPy/MuJoCo worker loop for FastSubprocVecEnv (never imports PyTorch/SB3).

Supports hosting multiple environments per worker process so 32 logical envs
share <=16 OS processes and OpenGL contexts, preventing Windows commit exhaustion.
"""

import traceback
from typing import Any, Dict, List


def worker_loop(
    remote: Any,
    parent_remote: Any,
    env_kwargs_list: List[Dict[str, Any]],
    seeds: List[int],
) -> None:
    """Run one or more DifferentialAGVBottleneckEnv instances in a PyTorch-free worker."""
    parent_remote.close()
    from envs.differential_agv_env import DifferentialAGVBottleneckEnv

    envs = [DifferentialAGVBottleneckEnv(**kw, seed=s) for kw, s in zip(env_kwargs_list, seeds)]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                results = []
                for env, act in zip(envs, data):
                    obs, reward, terminated, truncated, info = env.step(act)
                    done = bool(terminated or truncated)
                    if done:
                        info = dict(info)
                        info["terminal_observation"] = obs
                        obs, _ = env.reset()
                    results.append((obs, reward, done, info))
                remote.send(results)
            elif cmd == "reset":
                obs_list = []
                for env, reset_seed in zip(envs, data):
                    s = reset_seed if isinstance(reset_seed, int) else None
                    obs, _ = env.reset(seed=s)
                    obs_list.append(obs)
                remote.send(obs_list)
            elif cmd == "get_spaces":
                remote.send((envs[0].observation_space, envs[0].action_space))
            elif cmd == "get_attr":
                remote.send([getattr(env, data) for env in envs])
            elif cmd == "set_attr":
                attr_name, val = data
                for env in envs:
                    setattr(env, attr_name, val)
                remote.send(None)
            elif cmd == "env_method":
                method_name, args, kwargs = data
                remote.send([getattr(env, method_name)(*args, **kwargs) for env in envs])
            elif cmd == "close":
                for env in envs:
                    env.close()
                remote.close()
                break
            else:
                raise NotImplementedError(f"Unknown worker command: {cmd}")
    except EOFError:
        for env in envs:
            env.close()
    except Exception:
        traceback.print_exc()
        for env in envs:
            env.close()
        raise
