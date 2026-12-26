import csv
from channels import np
from settings import N_UE, VALID, TRAIN


def run(seed, root, users=N_UE, tag="", cache=None, routes=TRAIN, epochs=50):
    from fine_td3 import actor, torch, train, evaluate, load

    torch.manual_seed(seed)
    with np.load(root / "teacher.npz") as f:
        x, y, c = [torch.from_numpy(f[k]) for k in ("S", "Y", "C")]
    pi = actor(users)
    optim = torch.optim.Adam(pi.parameters(), lr=0.0005)
    if cache is None:
        cache = root / "cache"
    valid = {k: load(k, cache) for k in VALID}
    best = -np.inf
    with open(root / f"bc{seed}.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["epoch", "loss", "validation"])
        for epoch in range(1, epochs + 1):
            losses = []
            for idx in torch.randperm(len(x)).split(256):
                u = pi(x[idx]) * 3 + 3
                # Soft assignment to six bin centers, emphasizing rate loss
                logp = torch.log_softmax(
                    -2 * (u.unsqueeze(-1) - torch.arange(6)) ** 2, dim=-1
                )
                cost = c[idx]
                ce = -logp.gather(-1, y[idx].long().unsqueeze(-1)).squeeze(-1)
                loss = ((logp.exp() * cost).sum(-1) + 0.06 * cost.amax(-1) * ce).mean()
                optim.zero_grad()
                loss.backward()
                optim.step()
                losses.append(loss.item())
            val = evaluate(pi, valid)[0]
            if val > best:
                best = val
                torch.save(
                    dict(state=pi.state_dict(), ep=epoch), root / f"pre{seed}{tag}.pt"
                )
            w.writerow([epoch, np.mean(losses), val])
            h.flush()
    print("pre", seed, best, flush=True)
    del valid
    train(
        seed,
        out=root,
        cache=cache,
        valid_routes=VALID,
        baseline_slot=21,
        users=users,
        tag=tag,
        routes=routes,
    )
