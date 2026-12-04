"""Lightweight SubprocVecEnv for Windows grouping envs into <=16 pure-MuJoCo processes."""

import multiprocessing as mp
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices, VecEnvObs, VecEnvStepReturn

from envs.vec_worker import worker_loop


def _stack_obs(obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Stack list of Dict observations into batched Dict arrays."""
    return {
        key: np.stack([obs[key] for obs in obs_list], axis=0)
        for key in obs_list[0].keys()
    }


class FastSubprocVecEnv(VecEnv):
    """Multi-process VecEnv whose workers run pure MuJoCo/NumPy (no PyTorch commit overhead)."""

    def __init__(self, env_kwargs_list: List[Dict[str, Any]], seeds: List[int], max_procs: int = 8) -> None:
        self.waiting = False
        self.closed = False
        n_envs = len(env_kwargs_list)
        n_procs = min(max_procs, n_envs)

        # Partition n_envs across n_procs workers evenly
        self._env_to_proc: List[Tuple[int, int]] = []
        proc_kwargs: List[List[Dict[str, Any]]] = [[] for _ in range(n_procs)]
        proc_seeds: List[List[int]] = [[] for _ in range(n_procs)]
        for idx, (kw, s) in enumerate(zip(env_kwargs_list, seeds)):
            p_idx = idx % n_procs
            local_idx = len(proc_kwargs[p_idx])
            proc_kwargs[p_idx].append(kw)
            proc_seeds[p_idx].append(s)
            self._env_to_proc.append((p_idx, local_idx))
        self._proc_env_counts = [len(lst) for lst in proc_kwargs]

        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(n_procs)])
        self.processes = []
        for work_remote, remote, kws, sds in zip(self.work_remotes, self.remotes, proc_kwargs, proc_seeds):
            proc = ctx.Process(
                target=worker_loop,
                args=(work_remote, remote, kws, sds),
                daemon=True,
            )
            proc.start()
            self.processes.append(proc)
            work_remote.close()

        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        super().__init__(n_envs, observation_space, action_space)

    def step_async(self, actions: np.ndarray) -> None:
        grouped: List[List[np.ndarray]] = [[] for _ in range(len(self.remotes))]
        for env_idx, (p_idx, _) in enumerate(self._env_to_proc):
            grouped[p_idx].append(actions[env_idx])
        for remote, act_list in zip(self.remotes, grouped):
            remote.send(("step", act_list))
        self.waiting = True

    def step_wait(self) -> VecEnvStepReturn:
        proc_results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs_list, rews, dones, infos = [], [], [], []
        for p_idx, local_idx in self._env_to_proc:
            o, r, d, inf = proc_results[p_idx][local_idx]
            obs_list.append(o)
            rews.append(r)
            dones.append(d)
            infos.append(inf)
        return _stack_obs(obs_list), np.asarray(rews, dtype=np.float32), np.asarray(dones, dtype=bool), infos

    def reset(self) -> VecEnvObs:
        grouped_seeds: List[List[Optional[int]]] = [[] for _ in range(len(self.remotes))]
        has_seeds = hasattr(self, "_seeds") and self._seeds is not None
        for env_idx, (p_idx, _) in enumerate(self._env_to_proc):
            grouped_seeds[p_idx].append(self._seeds[env_idx] if has_seeds else None)
        for remote, seed_list in zip(self.remotes, grouped_seeds):
            remote.send(("reset", seed_list))
        proc_obs = [remote.recv() for remote in self.remotes]
        if has_seeds:
            self._seeds = None
        obs_list = [proc_obs[p_idx][local_idx] for p_idx, local_idx in self._env_to_proc]
        return _stack_obs(obs_list)

    def seed(self, seed: Optional[int] = None) -> Sequence[Optional[int]]:
        if seed is None:
            self._seeds = None
            return [None] * self.num_envs
        self._seeds = [seed + i for i in range(self.num_envs)]
        return self._seeds

    def close(self) -> None:
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                try:
                    remote.recv()
                except Exception:
                    pass
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for proc in self.processes:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
        self.closed = True

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> List[Any]:
        for remote in self.remotes:
            remote.send(("get_attr", attr_name))
        proc_vals = [remote.recv() for remote in self.remotes]
        idx_list = self._get_indices(indices)
        return [proc_vals[self._env_to_proc[i][0]][self._env_to_proc[i][1]] for i in idx_list]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        # Broadcast to workers containing target indices
        target_procs = {self._env_to_proc[i][0] for i in self._get_indices(indices)}
        for p_idx in target_procs:
            self.remotes[p_idx].send(("set_attr", (attr_name, value)))
        for p_idx in target_procs:
            self.remotes[p_idx].recv()

    def env_method(self, method_name: str, *method_args, indices: VecEnvIndices = None, **method_kwargs) -> List[Any]:
        target_procs = sorted({self._env_to_proc[i][0] for i in self._get_indices(indices)})
        proc_vals: Dict[int, List[Any]] = {}
        for p_idx in target_procs:
            self.remotes[p_idx].send(("env_method", (method_name, method_args, method_kwargs)))
        for p_idx in target_procs:
            proc_vals[p_idx] = self.remotes[p_idx].recv()
        idx_list = self._get_indices(indices)
        return [proc_vals[self._env_to_proc[i][0]][self._env_to_proc[i][1]] for i in idx_list]

    def env_is_wrapped(self, wrapper_class: Type, indices: VecEnvIndices = None) -> List[bool]:
        return [False for _ in self._get_indices(indices)]
