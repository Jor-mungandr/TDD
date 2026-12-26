"""TD3 training against the same joint-CMT replay used for testing."""
import copy
import csv
import json
from collections import deque
from contextlib import redirect_stdout
from io import StringIO

from channels import reset
from fine_td3 import actor, net, np, torch
from joint_cmt import load_trajectory, make_env, prepare_global, rollout
from offline_cmt_nlos_light import STEPS
from settings import ACTION_DIM, DT, LAYOUT, N_AP, STATE_PER_UE, TRAIN
from trajectory_v2 import generate_trajectory_episode


def binary_action(value):
    return torch.where(value >= 0, 1.0, -1.0)


class JointTD3:
    def __init__(self, users, seed, batch_size):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.batch_size = batch_size
        self.actor = actor(users)
        dim = users * STATE_PER_UE
        self.critics = (net(dim + ACTION_DIM, 1), net(dim + ACTION_DIM, 1))
        self.targets = tuple(copy.deepcopy(m).requires_grad_(False)
                             for m in (self.actor, *self.critics))
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-5)
        self.critic_optimizer = torch.optim.Adam(
            [p for critic in self.critics for p in critic.parameters()], lr=3e-4
        )
        self.buffer = deque(maxlen=50_000)
        self.updates = 0

    @torch.no_grad()
    def action(self, state, exploration=0.0):
        value = self.actor(torch.from_numpy(state)).numpy()
        if exploration > 0:
            value = np.clip(value + self.rng.normal(0, exploration, value.shape), -1, 1)
        return value

    def observe(self, state, action, reward, next_state, terminal):
        self.buffer.append((state, action, [reward], next_state, [float(terminal)]))
        if len(self.buffer) < self.batch_size:
            return
        sample = [self.buffer[i] for i in self.rng.choice(
            len(self.buffer), self.batch_size, replace=False
        )]
        x, u, r, y, done = (torch.from_numpy(np.asarray(values, dtype=np.float32))
                            for values in zip(*sample))
        target_actor, target_q1, target_q2 = self.targets
        q1, q2 = self.critics
        with torch.no_grad():
            noise = (0.2 * torch.randn_like(u)).clamp(-0.5, 0.5)
            target_action = binary_action((target_actor(y) + noise).clamp(-1, 1))
            target_input = torch.cat((y, target_action), dim=1)
            goal = r + 0.95 * (1 - done) * torch.minimum(
                target_q1(target_input), target_q2(target_input)
            )
        critic_input = torch.cat((x, u), dim=1)
        loss = (q1(critic_input) - goal).square().mean() + (q2(critic_input) - goal).square().mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()
        self.updates += 1
        if self.updates % 2 == 0:
            raw = self.actor(x)
            action = raw + (binary_action(raw) - raw).detach()
            self.actor_optimizer.zero_grad(set_to_none=True)
            (-q1(torch.cat((x, action), dim=1)).mean()).backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()
            with torch.no_grad():
                for current, target in zip((self.actor, *self.critics), self.targets):
                    torch._foreach_lerp_(list(target.parameters()), list(current.parameters()), 0.05)


def make_training_track(path, c, seed):
    rng_seed = 100_000 + seed
    with redirect_stdout(StringIO()):
        pos, vel, _, _, left, right = generate_trajectory_episode(
            seed, rng_seed, num_users=c.ue, max_steps=STEPS + 1,
            v_min=c.v[0], v_max=c.v[-1], speed_regime_enabled=False,
        )
    if len(pos) != STEPS + 1:
        raise RuntimeError(f"Training route {seed} must have {STEPS + 1} positions")
    np.savez_compressed(path, user_pos_seq=pos, user_vel_seq=vel, num_users=c.ue,
                        num_aps=N_AP - 1, gen_seed=seed, episode_rng_seed=rng_seed,
                        dt=DT, layout=LAYOUT, total_aps=N_AP, v_min=left, v_max=right)


def train(c, out):
    tracks = out / "training_trajectories"
    tracks.mkdir()
    routes = TRAIN[:c.train_routes]
    for seed in routes:
        make_training_track(tracks / f"{seed}.npz", c, seed)
    env = make_env(c.ue, c.bs, c.ap, c.grid_m)
    tables = prepare_global(env, policy_widths=c.widths)
    metadata = {
        "scheme": "global_cmt", "action_encoding": "signed_binary_per_axis",
        "ue": c.ue, "total_aps": N_AP, "layout": LAYOUT, "dt": DT, "grid_m": c.grid_m,
        "small_rf": 8, "nlos": True, "reradiation": False, "widths": list(c.widths),
        "v": c.v, "main_power_dbm": c.bs, "small_power_dbm": c.ap,
        "prebeam_snr_db": c.prebeam_snr, "frames_per_track": STEPS,
        "training_seeds": routes,
    }

    def run_route(route, policy, on_transition=None):
        velocities = load_trajectory(env, tracks / f"{route}.npz", STEPS, reset)
        result = rollout(
            env, tables, STEPS, velocities, policies=[policy],
            prebeam_snr_db=c.prebeam_snr, on_transition=on_transition,
        )
        scores = result["policies"][0]
        if len(scores) != STEPS or not np.isfinite(scores).all():
            raise RuntimeError(f"Invalid joint CMT rollout: {route}")
        return float(np.mean(scores))

    for seed in c.seeds:
        learner = JointTD3(c.ue, seed, c.batch_size)
        with (out / f"train{seed}.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["epoch", "train_se", "td3_updates"])
            for epoch in range(c.epochs):
                order = learner.rng.permutation(routes)
                scores = [run_route(route, lambda x: learner.action(x, 0.18), learner.observe)
                          for route in order]
                writer.writerow([epoch + 1, np.mean(scores), learner.updates])
                output.flush()
                print(f"seed={seed} epoch={epoch + 1} train={np.mean(scores):.3f} "
                      f"updates={learner.updates}", flush=True)
        path = out / f"model{seed}.pt"
        torch.save({"state": learner.actor.state_dict(), "epoch": c.epochs}, path)
        path.with_suffix(".json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (out / "READY").touch()
