"""
mappo_agent.py — CTDE MAPPO Network, Feature/Action Bridge, and Trainer
=======================================================================
Train:
    python mappo_agent.py --episodes 400 --steps 2500 --save-path mappo_policy.pt
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from sim_core import (
    AVAILABLE_SHAPES,
    CoverageGrid,
    DroneState,
    MapSpec,
    SimConfig,
    SwarmSimulator,
    apply_obstacle_clearance,
)

OBS_DIM = 38
STATE_DIM = 54
ACT_DIM = 11


class MAPPOActorCritic(nn.Module):
    """Parameter-shared decentralized actor + centralized global-state critic."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        state_dim: int = STATE_DIM,
        act_dim: int = ACT_DIM,
        hidden: int = 128,
    ):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy()

    def evaluate(
        self, obs: torch.Tensor, state: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = Categorical(logits=self.actor(obs))
        return dist.log_prob(actions), dist.entropy(), self.critic(state).squeeze(-1)

    def value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(state).squeeze(-1)


def build_local_observation(
    ego: DroneState,
    peers: List[DroneState],
    grid: CoverageGrid,
    pad_path_dists: np.ndarray,
    step_frac: float = 0.0,
) -> np.ndarray:
    """Builds a fixed 38-dim scale- and shape-invariant local observation vector."""
    half = max(float(grid.size) * 0.5, 1e-6)
    num_drones = max(grid.num_drones, 1)

    # 1. Ego kinematics (6)
    ego_feats = np.array(
        [
            np.clip(ego.pos[0] / half, -1.5, 1.5),
            np.clip(ego.pos[1] / half, -1.5, 1.5),
            np.clip(ego.vel[0] / 2.2, -1.5, 1.5),
            np.clip(ego.vel[1] / 2.2, -1.5, 1.5),
            np.clip(ego.pos[2] / 2.4, 0.0, 1.5),
            np.clip((half - max(abs(ego.pos[0]), abs(ego.pos[1]))) / half, 0.0, 1.0),
        ],
        dtype=np.float32,
    )

    # 2. Battery & local map progress (5)
    belief_unc = grid.drone_belief_uncertainty[ego.id]
    free_unc = belief_unc[grid.free_cells]
    explored_frac = float(np.mean(free_unc <= 0.25)) if len(free_unc) > 0 else 1.0
    status_feats = np.array(
        [
            1.0 if grid.battery_enabled else 0.0,
            np.clip(ego.battery / 100.0, 0.0, 1.0),
            1.0 if ego.is_charging else 0.0,
            explored_frac,
            float(np.clip(step_frac, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )

    # 3. Pad telemetry for up to 2 pads using A* navigable path distances (10)
    pad_feats = np.zeros(10, dtype=np.float32)
    active_peers = [p for p in peers if p.active and p.id != ego.id]
    for p_idx in range(min(2, len(grid.charging_stations))):
        pad_xy = grid.charging_stations[p_idx]
        rel = (pad_xy - ego.pos[:2]) / max(float(grid.size), 1e-6)
        p_dist = (
            float(pad_path_dists[p_idx])
            if len(pad_path_dists) > p_idx
            else float(np.linalg.norm(pad_xy - ego.pos[:2]))
        )
        est_req = (11.0 + 1.35 * p_dist) / 100.0
        occ = 0
        for p in active_peers:
            if np.linalg.norm(p.pos[:2] - pad_xy) < 1.35 and (
                p.is_charging or p.target[2] < 0.5
            ):
                occ += 1
            elif (
                np.linalg.norm(p.target[:2] - pad_xy) < 1.0
                and p.battery <= ego.battery + 3.0
            ):
                occ += 1
        base = p_idx * 5
        pad_feats[base : base + 5] = [
            rel[0],
            rel[1],
            p_dist / (1.5 * grid.size),
            est_req,
            occ / max(1, num_drones - 1),
        ]

    # 4. 8-sector directional uncertainty & peer proximity (16)
    free_pts = grid.cell_centers[grid.free_cells]
    vecs = free_pts - ego.pos[:2]
    angles = (np.arctan2(vecs[:, 1], vecs[:, 0]) + np.pi) % (2.0 * np.pi)
    sector_ids = np.floor(angles / (np.pi / 4.0)).astype(int) % 8

    sec_unc = np.zeros(8, dtype=np.float32)
    for s in range(8):
        mask = sector_ids == s
        if np.any(mask):
            sec_unc[s] = float(np.mean(free_unc[mask]))

    sec_peer = np.zeros(8, dtype=np.float32)
    sigma = max(4.0, 0.25 * float(grid.size))
    for p in active_peers:
        pvec = p.pos[:2] - ego.pos[:2]
        dist = float(np.linalg.norm(pvec))
        ang = (np.arctan2(pvec[1], pvec[0]) + np.pi) % (2.0 * np.pi)
        s = int(np.floor(ang / (np.pi / 4.0))) % 8
        sec_peer[s] = max(sec_peer[s], float(np.exp(-dist / sigma)))

    id_phase = np.array(
        [float(ego.id) / max(1.0, float(num_drones - 1))], dtype=np.float32
    )
    return np.concatenate(
        [ego_feats, status_feats, pad_feats, sec_unc, sec_peer, id_phase]
    )


def build_global_state(
    local_obs: np.ndarray, drones: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """Augments local observation with true global swarm/coverage state for the critic."""
    n = max(len(drones), 1)
    n_active = sum(1 for d in drones if d.active)
    n_depleted = sum(1 for d in drones if d.depleted)
    n_charging = sum(1 for d in drones if d.is_charging)
    n_pads = max(len(grid.charging_stations), 1)

    slots = np.zeros(12, dtype=np.float32)
    for i in range(min(4, len(drones))):
        d = drones[i]
        slots[i * 3 : i * 3 + 3] = [
            1.0 if d.active else 0.0,
            np.clip(d.battery / 100.0, 0.0, 1.0),
            1.0 if d.is_charging else 0.0,
        ]

    global_tail = np.concatenate(
        [
            np.array(
                [
                    grid.combined_coverage_pct / 100.0,
                    n_active / n,
                    n_depleted / n,
                    n_charging / n_pads,
                ],
                dtype=np.float32,
            ),
            slots,
        ]
    )
    return np.concatenate([local_obs, global_tail])


def decode_action_to_waypoint(
    action: int, ego: DroneState, grid: CoverageGrid
) -> np.ndarray:
    """Maps discrete tactical action [0..10] into a safe 3D waypoint [x, y, z]."""
    # Actions 9 & 10: Route to Pad 0 or Pad 1
    if action in (9, 10) and len(grid.charging_stations) > 0:
        pad = grid.charging_stations[(action - 9) % len(grid.charging_stations)]
        horiz = float(np.linalg.norm(pad - ego.pos[:2]))
        target_z = 0.06 if horiz < 0.65 else 2.4
        return np.array([float(pad[0]), float(pad[1]), target_z])

    # Action 8: Low-power standoff hover in place
    if action == 8 or not np.any(grid.free_cells):
        return np.array([float(ego.pos[0]), float(ego.pos[1]), 2.4])

    # Actions 0..7: Highest-score unvisited cell in angular sector `action`
    free_pts = grid.cell_centers[grid.free_cells]
    free_unc = grid.drone_belief_uncertainty[ego.id][grid.free_cells]
    vecs = free_pts - ego.pos[:2]
    dists = np.linalg.norm(vecs, axis=1)
    angles = (np.arctan2(vecs[:, 1], vecs[:, 0]) + np.pi) % (2.0 * np.pi)
    sector_ids = np.floor(angles / (np.pi / 4.0)).astype(int) % 8

    mask = sector_ids == (action % 8)
    if not np.any(mask):
        mask = np.ones(len(free_pts), dtype=bool)

    cand_pts = free_pts[mask]
    cand_unc = free_unc[mask]
    cand_dists = dists[mask]
    scores = (cand_unc**2) / (0.25 * cand_dists + 1.0)
    best_xy = apply_obstacle_clearance(cand_pts[int(np.argmax(scores))], grid)
    return np.array([float(best_xy[0]), float(best_xy[1]), 2.4])


class MultiAgentCoverageEnv:
    """Lightweight RL wrapper stepping SwarmSimulator at 10-step (0.1s) planner ticks."""

    def __init__(self, map_spec: MapSpec, config: SimConfig):
        self.sim = SwarmSimulator(map_spec=map_spec, config=config)
        self.physics_step = 0
        self.prev_cov = 0.0

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        self.physics_step = 0
        self.prev_cov = self.sim.grid.combined_coverage_pct
        return self._get_obs_and_states()

    def _get_obs_and_states(self) -> Tuple[np.ndarray, np.ndarray]:
        from algorithms import _query_pad_path_distances

        drones = self.sim.drones
        grid = self.sim.grid
        all_pos = np.array([d.pos for d in drones])
        step_frac = self.physics_step / max(1, self.sim.config.max_steps)

        obs_list, state_list = [], []
        for i, d in enumerate(drones):
            dists = np.linalg.norm(all_pos - d.pos, axis=1)
            peers = [
                drones[j]
                for j in range(len(drones))
                if j != i and dists[j] <= d.comm_radius
            ]
            pad_dists = _query_pad_path_distances(d.pos[:2], grid)
            obs = build_local_observation(d, peers, grid, pad_dists, step_frac)
            obs_list.append(obs)
            state_list.append(build_global_state(obs, drones, grid))

        return np.asarray(obs_list, dtype=np.float32), np.asarray(
            state_list, dtype=np.float32
        )

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        cfg = self.sim.config
        drones = self.sim.drones
        grid = self.sim.grid
        kp, kd, mass = 6.0, 4.5, 1.2

        prev_bat = np.array([d.battery for d in drones], dtype=np.float32)
        prev_dep = np.array([d.depleted for d in drones], dtype=bool)

        for i, d in enumerate(drones):
            if not d.active:
                d.target[:] = (d.pos[0], d.pos[1], 0.15)
                self.sim._nav_targets[i][:] = d.target
                continue
            d.target[:] = decode_action_to_waypoint(int(actions[i]), d, grid)
            if self.sim.router is not None:
                wp_xy = self.sim.router.next_waypoint(d.pos[:2], d.target[:2])
                self.sim._nav_targets[i][:] = (wp_xy[0], wp_xy[1], d.target[2])
            else:
                self.sim._nav_targets[i][:] = d.target

        done = False
        for _ in range(10):
            for i, d in enumerate(drones):
                d.pos[:] = self.sim.data.qpos[i * 7 : i * 7 + 3]
                d.vel[:] = self.sim.data.qvel[i * 6 : i * 6 + 3]
                self.sim.data.qpos[i * 7 + 3 : i * 7 + 7] = (1.0, 0.0, 0.0, 0.0)
                self.sim.data.qvel[i * 6 + 3 : i * 6 + 6] = (0.0, 0.0, 0.0)

            if cfg.battery_enabled:
                self.sim._update_battery_and_charging()

            if self.physics_step % 4 == 0:
                grid.update_from_cameras(
                    drones,
                    self.sim.body_ids,
                    self.sim.cam_spec,
                    self.sim.model,
                    self.sim.data,
                )

            for i, d in enumerate(drones):
                acc = (
                    np.clip((self.sim._nav_targets[i] - d.pos) * kp, -7.0, 7.0)
                    - kd * d.vel
                )
                self.sim.data.ctrl[i * 3 : i * 3 + 3] = [
                    mass * acc[0],
                    mass * acc[1],
                    mass * (acc[2] + 9.81),
                ]

            mujoco.mj_step(self.sim.model, self.sim.data)
            self.physics_step += 1

            cov_pct = grid.combined_coverage_pct
            if (
                cov_pct >= 99.8
                or not any(d.active for d in drones)
                or self.physics_step >= cfg.max_steps
            ):
                done = True
                break

        cov_now = grid.combined_coverage_pct
        team_reward = 12.0 * (cov_now - self.prev_cov) - 0.05
        if cov_now >= 99.8:
            team_reward += 50.0
        self.prev_cov = cov_now

        rewards = np.full(len(drones), team_reward, dtype=np.float32)
        for i, d in enumerate(drones):
            if d.depleted and not prev_dep[i]:
                rewards[i] -= 40.0
            if d.is_charging:
                if d.battery < 90.0:
                    rewards[i] += 0.40 * max(0.0, d.battery - prev_bat[i])
                elif d.battery >= 95.0:
                    rewards[i] -= 0.25  # Discourage pad camping once full
            # Penalize hovering directly above a pad occupied by another drone
            if d.active and not d.is_charging and len(grid.charging_stations) > 0:
                for pad_xy in grid.charging_stations:
                    if np.linalg.norm(d.pos[:2] - pad_xy) < 1.5:
                        occupied = any(p.id != d.id and p.is_charging for p in drones)
                        if occupied:
                            rewards[i] -= 0.30

        obs_next, state_next = self._get_obs_and_states()
        return obs_next, state_next, rewards, done


def train_mappo(
    episodes: int = 400,
    max_steps: int = 2500,
    save_path: str = "mappo_policy.pt",
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ppo_epochs: int = 4,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = MAPPOActorCritic().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    for ep in range(episodes):
        shape = AVAILABLE_SHAPES[ep % len(AVAILABLE_SHAPES)]
        battery_on = (ep % 4) != 0  # 75% with_battery, 25% no_battery
        wall_mode = "hard" if (ep % 2) == 0 else "soft"
        map_spec = MapSpec.generate_random(
            size=20.0,
            resolution=40,
            num_obstacles=int(2 + (ep % 5)),
            num_stations=2,
            shape=shape,
            wall_mode=wall_mode,
            seed=1000 + ep,
        )
        cfg = SimConfig(
            num_drones=4,
            max_steps=max_steps,
            battery_enabled=battery_on,
            battery_drain_base=0.030,
            battery_drain_vel=0.045,
            mode="headless",
            save_plots=False,
            save_metrics=False,
            verbose=False,
        )
        env = MultiAgentCoverageEnv(map_spec, cfg)
        obs, state = env.reset()

        obs_buf, state_buf, act_buf, logp_buf, rew_buf, val_buf = [], [], [], [], [], []
        done = False
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            state_t = torch.tensor(state, dtype=torch.float32, device=device)
            with torch.no_grad():
                actions, logps, _ = policy.act(obs_t, deterministic=False)
                values = policy.value(state_t)

            next_obs, next_state, rewards, done = env.step(actions.cpu().numpy())
            obs_buf.append(obs)
            state_buf.append(state)
            act_buf.append(actions.cpu().numpy())
            logp_buf.append(logps.cpu().numpy())
            rew_buf.append(rewards)
            val_buf.append(values.cpu().numpy())
            obs, state = next_obs, next_state

        # GAE-Lambda return calculation per agent
        T, N = len(rew_buf), len(env.sim.drones)
        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            next_val = val_buf[t + 1] if t + 1 < T else np.zeros(N, dtype=np.float32)
            delta = rew_buf[t] + gamma * next_val - val_buf[t]
            last_gae = delta + gamma * gae_lambda * last_gae
            adv[t] = last_gae
        returns = adv + np.asarray(val_buf, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        b_obs = torch.tensor(
            np.concatenate(obs_buf), dtype=torch.float32, device=device
        )
        b_state = torch.tensor(
            np.concatenate(state_buf), dtype=torch.float32, device=device
        )
        b_act = torch.tensor(np.concatenate(act_buf), dtype=torch.long, device=device)
        b_old_logp = torch.tensor(
            np.concatenate(logp_buf), dtype=torch.float32, device=device
        )
        b_adv = torch.tensor(adv.reshape(-1), dtype=torch.float32, device=device)
        b_ret = torch.tensor(returns.reshape(-1), dtype=torch.float32, device=device)

        for _ in range(ppo_epochs):
            new_logp, entropy, new_val = policy.evaluate(b_obs, b_state, b_act)
            ratio = torch.exp(new_logp - b_old_logp)
            surr1 = ratio * b_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = 0.5 * ((new_val - b_ret) ** 2).mean()
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()

        if (ep + 1) % 20 == 0 or ep == 0:
            alive = sum(1 for d in env.sim.drones if d.active)
            print(
                f"Ep {ep+1:04d}/{episodes} | Shape: {shape:<7} | Bat: {str(battery_on):<5} | "
                f"Cov: {env.sim.grid.combined_coverage_pct:5.1f}% | Alive: {alive}/{N} | "
                f"MeanRew: {np.mean(rew_buf):6.2f}"
            )

    torch.save(policy.state_dict(), save_path)
    print(f"Saved MAPPO policy checkpoint to '{save_path}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CTDE MAPPO on SwarmSimulator")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--save-path", type=str, default="mappo_policy.pt")
    args = parser.parse_args()
    train_mappo(episodes=args.episodes, max_steps=args.steps, save_path=args.save_path)
