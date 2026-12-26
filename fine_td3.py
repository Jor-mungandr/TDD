from channels import np, link
from settings import N_AP, N_UE, OBS_PER_UE, STATE_PER_UE, ACTION_DIM, VALID, TRAIN
import time
import torch
from torch import nn
import copy, csv

torch.set_num_threads(1)


def net(dim, out):
    return nn.Sequential(
        nn.Linear(dim, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, out),
    )


def actor(users=N_UE):
    pi = nn.Sequential(net(STATE_PER_UE * users, ACTION_DIM), nn.Tanh())
    with torch.no_grad():
        pi[0][-1].weight.mul_(0.05)
        pi[0][-1].bias.fill_(0.0)
    return pi


# Residual in bin steps around index 3, with identical nearest-bin rounding.
def quant(a):
    return torch.floor(3 * a + 0.5).clamp(-3, 2) / 3


def delta(a):
    return np.clip(np.floor(3 * a + 0.5), -3, 2).astype(int)


def center(a):
    return (delta(a) / 3).astype("f")


def slots(a):
    uv = (3 + delta(a)).reshape(N_AP, 2)
    return uv[:, 0] * 6 + uv[:, 1]


def load(seed, cache):
    import zipfile

    for _ in range(600):
        try:
            with np.load(cache / f"{seed}.npz") as f:
                return f["H"], f["J"], f["X"]
        except (FileNotFoundError, zipfile.BadZipFile, EOFError):
            time.sleep(1)
    raise RuntimeError(f"Missing trajectory {seed}")


def start(X):
    return np.concatenate((X[0], X[0], np.zeros(X.shape[1] // OBS_PER_UE, np.float32)))


def advance(x, x0, rho):
    return np.concatenate((x, x0, rho)).astype("f")


@torch.no_grad()
def evaluate(pi, ds):
    totals = []
    records = []
    for seed, (H, J, X) in ds.items():
        s = start(X)
        values = []
        for t in range(len(H)):
            a = pi(torch.from_numpy(s)).numpy()
            idx = slots(a)
            rate, rho = link(H[t], J[t], idx)
            values.append(rate.sum())
            records.append([seed, t, *idx, *rate])
            s = advance(X[t + 1], X[t], rho)
        totals.append(np.mean(values))
    return np.mean(totals), np.array(records)


def train(
    seed,
    *,
    out,
    cache,
    valid_routes=VALID,
    baseline_slot=21,
    users=N_UE,
    tag="",
    routes=TRAIN,
):
    dim = STATE_PER_UE * users
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pi = actor(users)
    q1 = net(dim + ACTION_DIM, 1)
    q2 = net(dim + ACTION_DIM, 1)
    pi.load_state_dict(
        torch.load(out / f"pre{seed}{tag}.pt", weights_only=True)["state"]
    )
    targets = [copy.deepcopy(m).requires_grad_(False) for m in [pi, q1, q2]]
    p0, q10, q20 = targets
    po = torch.optim.Adam(pi.parameters(), lr=0.00001)
    qo = torch.optim.Adam([*q1.parameters(), *q2.parameters()], lr=0.0003)
    replay = torch.empty(200 * len(routes), 2 * dim + ACTION_DIM + 2)
    n = 0
    valid = {k: load(k, cache) for k in valid_routes}
    best = -np.inf
    with open(out / f"train{seed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "train_rate", "reward", "validation_rate"])
        for ep, route in enumerate(routes, 1):
            H, J, X = load(route, cache)
            s = start(X)
            rs = []
            rewards = []
            for t in range(200):
                with torch.no_grad():
                    a = pi(torch.from_numpy(s)).numpy()
                a = np.clip(
                    a
                    + rng.normal(
                        0, 0.18 - (ep - 1) * 0.12 / max(1, len(routes) - 1), ACTION_DIM
                    ),
                    -1.0,
                    1.0,
                ).astype("f")
                rates, rho = link(H[t], J[t], slots(a))
                ref = link(H[t], J[t], np.full(N_AP, baseline_slot))[0].sum()
                reward = 0.8 * (rates.sum() - ref)
                ns = advance(X[t + 1], X[t], rho)
                replay[n] = torch.from_numpy(
                    np.concatenate((s, center(a), [reward, float(t == 199)], ns))
                )
                n += 1
                s = ns
                rs.append(rates.sum())
                rewards.append(reward)
                if n < 128:
                    continue
                x, u, r, done, y = torch.index_select(
                    replay, 0, torch.randint(n, (128,))
                ).split([dim, ACTION_DIM, 1, 1, dim], 1)
                with torch.no_grad():
                    v = (p0(y) + (0.2 * torch.randn_like(u)).clamp(-0.5, 0.5)).clamp(
                        -1, 1
                    )
                    z = torch.cat((y, quant(v)), 1)
                    target = r + 0.95 * (1 - done) * torch.minimum(q10(z), q20(z))
                z = torch.cat((x, u), 1)
                loss = (q1(z) - target).square().mean() + (
                    q2(z) - target
                ).square().mean()
                qo.zero_grad(set_to_none=True)
                loss.backward()
                qo.step()
                if n % 2 == 0:
                    po.zero_grad(set_to_none=True)
                    raw = pi[0](x)
                    continuous = raw.tanh()
                    executed = continuous + (quant(continuous) - continuous).detach()
                    penalty = (
                        0.5 * torch.relu(raw.abs() - 0.65).square().mean()
                        + 0.02 * raw.square().mean()
                    )
                    (-q1(torch.cat((x, executed), 1)).mean() + penalty).backward()
                    torch.nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
                    po.step()
                    with torch.no_grad():
                        for m, mt in zip([pi, q1, q2], targets):
                            torch._foreach_lerp_(
                                list(mt.parameters()), list(m.parameters()), 0.05
                            )
            val = ""
            if ep % 5 == 0 or ep == len(routes):
                val = evaluate(pi, valid)[0]
                if val > best:
                    best = val
                    torch.save(
                        dict(ep=ep, state=pi.state_dict()), out / f"best{seed}{tag}.pt"
                    )
                print(seed, ep, round(np.mean(rs), 3), round(val, 3), flush=True)
            w.writerow([ep, np.mean(rs), np.mean(rewards), val])
            f.flush()
    torch.save(
        dict(
            ep=len(routes),
            state=pi.state_dict(),
            q1=q1.state_dict(),
            q2=q2.state_dict(),
        ),
        out / f"last{seed}{tag}.pt",
    )
