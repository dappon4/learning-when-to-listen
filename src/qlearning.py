"""Offline fitted Q-learning and one-step reward regression."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from config import DELTA_T
from .stopping import CONTINUE, STOP, observations, outcomes

BATCH_SIZE = 256
LEARNING_RATE = 3e-4
TARGET_SYNC = 250
VALIDATE_EVERY = 500


class QNetwork(nn.Sequential):
    def __init__(self, dim):
        super().__init__(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))


class CostIndependentStopQ(nn.Module):
    """Q network with a cost-independent STOP head."""

    def __init__(self, dim):
        super().__init__()
        if dim < 2:
            raise ValueError("dim must include state features and a cost column")
        self.shared_input = nn.Linear(dim - 1, 64)
        self.hidden = nn.Linear(64, 64)
        self.cost_projection = nn.Parameter(torch.zeros(64))
        self.continue_head = nn.Linear(64, 1)
        self.stop_head = nn.Linear(64, 1)

    def forward(self, inputs):
        state, cost = inputs[..., :-1], inputs[..., -1:]
        shared = self.hidden(torch.relu(self.shared_input(state)))
        stop = self.stop_head(torch.relu(shared))
        cont = self.continue_head(torch.relu(shared + cost * self.cost_projection))
        return torch.cat((cont, stop), dim=-1)


def network_for(architecture, dim):
    if architecture == "mlp":
        return QNetwork(dim)
    if architecture == "cost_independent_stop":
        return CostIndependentStopQ(dim)
    raise ValueError(f"unknown architecture: {architecture}")


def continue_target(cost, next_value):
    return next_value - cost * DELTA_T


def legal_next_value(next_q, horizon):
    q_continue = next_q[:, CONTINUE].masked_fill(horizon, -torch.inf)
    return torch.maximum(q_continue, next_q[:, STOP])


def double_next_value(online_q, target_q, horizon):
    """Select a legal next action online and evaluate it with the lagged net."""
    choose_stop = horizon | (online_q[:, STOP] >= online_q[:, CONTINUE])
    return torch.where(choose_stop, target_q[:, STOP], target_q[:, CONTINUE])


def with_cost(base, cost):
    return torch.cat((base, torch.full_like(base[..., :1], cost)), dim=-1)


def learn(method, seed, train, validation, costs, device, updates, model_dir,
          backup="max", architecture="mlp", on_validation=None):
    if backup not in {"max", "double"}:
        raise ValueError("backup must be 'max' or 'double'")
    if architecture not in {"mlp", "cost_independent_stop"}:
        raise ValueError("unknown architecture: " + architecture)
    temporal = method != "confidence_q"
    base = torch.as_tensor(observations(train, temporal), device=device)
    validation_base = observations(validation, temporal)
    n, horizon, state_dim = base.shape
    stop_rewards = torch.as_tensor(
        np.where(train["probabilities"].argmax(axis=2) == train["labels"][:, None], 1., -1.),
        dtype=torch.float32, device=device,
    )
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    net = network_for(architecture, state_dim + 1).to(device)
    target = None
    if method != "myopic":
        target = network_for(architecture, state_dim + 1).to(device).eval()
        target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{method}_seed{seed}"
    best, history = -np.inf, []
    for update in range(updates + 1):
        if update:
            clip = torch.randint(n, (BATCH_SIZE,), device=device, generator=rng)
            step = torch.randint(horizon, (BATCH_SIZE,), device=device, generator=rng)
            cost = torch.rand(BATCH_SIZE, device=device, generator=rng)
            q = net(torch.cat((base[clip, step], cost[:, None]), dim=1))
            loss = F.smooth_l1_loss(q[:, STOP], stop_rewards[clip, step], reduction="sum")
            valid = step < horizon - 1
            valid_count = int(valid.sum())
            if valid_count:
                vclip, vstep, vcost = clip[valid], step[valid] + 1, cost[valid]
                with torch.no_grad():
                    if target is None:
                        next_value = stop_rewards[vclip, vstep]
                    else:
                        next_obs = torch.cat((base[vclip, vstep], vcost[:, None]), dim=1)
                        target_q = target(next_obs)
                        if backup == "double":
                            next_value = double_next_value(net(next_obs), target_q, vstep == horizon - 1)
                        else:
                            next_value = legal_next_value(target_q, vstep == horizon - 1)
                    wanted = continue_target(vcost, next_value)
                loss = loss + F.smooth_l1_loss(q[valid, CONTINUE], wanted, reduction="sum")
            loss = loss / (BATCH_SIZE + valid_count)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            if target is not None and update % TARGET_SYNC == 0:
                target.load_state_dict(net.state_dict())

        if update % VALIDATE_EVERY == 0 or update == updates:
            returns = [outcomes(validation, rollout(net, validation_base, c, device), c)[2].mean()
                       for c in costs]
            score = float(np.mean(returns))
            history.append({"update": update, "validation_return": score})
            if on_validation is not None:
                on_validation(history[-1])
            checkpoint = {"state_dict": net.state_dict(), "observation_dim": state_dim + 1,
                          "method": method, "seed": seed, "update": update,
                          "backup": backup if target is not None else "one_step",
                          "architecture": architecture}
            if update == 0:
                torch.save(checkpoint, model_dir / f"{stem}_initial.pt")
            if score > best:
                best = score
                torch.save(checkpoint, model_dir / f"{stem}.pt")
    print(f"  Best validation return {best:.4f}", flush=True)
    return history


def load_policy(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = network_for(saved.get("architecture", "mlp"), saved["observation_dim"]).to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval()


@torch.inference_mode()
def q_values(model, base_observations, cost, device):
    states = torch.as_tensor(base_observations, device=device)
    return model(with_cost(states, cost)).cpu().numpy()


@torch.inference_mode()
def rollout(model, base_observations, cost, device):
    states = torch.as_tensor(base_observations, device=device)
    n, horizon, _ = states.shape
    active = torch.arange(n, device=device)
    stops = torch.full((n,), horizon - 1, dtype=torch.long, device=device)
    for step in range(horizon - 1):
        if active.numel() == 0:
            break
        q = model(with_cost(states[active, step], cost))
        stop = q[:, STOP] >= q[:, CONTINUE]
        stops[active[stop]] = step
        active = active[~stop]
    return stops.cpu().numpy()
