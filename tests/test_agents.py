"""Unit tests for the replay buffer, the epsilon schedule, the TD targets and tabular Q-learning."""

import numpy as np
import pytest
import torch

import agents.dqn as dqn_module
from agents.dqn import DQNAgent, QNetwork, ReplayBuffer
from agents.tabular import update_q
from common.utils import linear_epsilon

CFG = {"gamma": 0.9, "batch_size": 2, "hidden": [8], "lr": 1e-3, "buffer_size": 10}


def make_agent(**overrides) -> DQNAgent:
    torch.manual_seed(0)
    return DQNAgent(obs_dim=1, n_actions=2, cfg={**CFG, **overrides}, rng=np.random.default_rng(0))


# ------------------------------- replay buffer ------------------------------- #
def test_replay_buffer_is_circular():
    buf = ReplayBuffer(capacity=3, obs_dim=1, rng=np.random.default_rng(0))
    for i in range(5):
        buf.add([i], 0, float(i), [i + 1], False)
    assert buf.size == 3
    assert sorted(buf.rewards.tolist()) == [2.0, 3.0, 4.0]  # the two oldest were overwritten


def test_latest_returns_the_last_transitions_in_order():
    buf = ReplayBuffer(capacity=4, obs_dim=1, rng=np.random.default_rng(0))
    for i in range(6):
        buf.add([i], 0, float(i), [i + 1], i == 5)
    _, _, rewards, _, dones = buf.latest(3)
    assert rewards.tolist() == [3.0, 4.0, 5.0]
    assert dones.tolist() == [0.0, 0.0, 1.0]


def test_sample_only_uses_stored_transitions():
    buf = ReplayBuffer(capacity=100, obs_dim=1, rng=np.random.default_rng(0))
    for i in range(5):
        buf.add([i], 0, float(i), [i + 1], False)
    _, _, rewards, _, _ = buf.sample(50)
    assert set(rewards.tolist()) <= {0.0, 1.0, 2.0, 3.0, 4.0}


# ------------------------------ epsilon schedule ----------------------------- #
@pytest.mark.parametrize(("step", "expected"), [(0, 1.0), (50, 0.525), (100, 0.05), (1000, 0.05)])
def test_linear_epsilon(step, expected):
    assert linear_epsilon(step, 1.0, 0.05, 100) == pytest.approx(expected)


# --------------------------------- networks ---------------------------------- #
@pytest.mark.parametrize("dueling", [False, True])
def test_q_network_output_shape(dueling):
    net = QNetwork(obs_dim=4, n_actions=3, hidden=(16,), dueling=dueling)
    assert net(torch.zeros(5, 4)).shape == (5, 3)


def test_epsilon_zero_is_greedy():
    agent = make_agent()
    with torch.no_grad():
        best = int(agent.q_net(torch.tensor([[0.5]])).argmax())
    assert all(agent.act([0.5], epsilon=0.0) == best for _ in range(20))


# -------------------------------- TD targets --------------------------------- #
def set_q(net: QNetwork, q_values):
    """Make the network output the same constant Q-values for every state."""
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.q_head.bias.copy_(torch.tensor(q_values))


def td_target(agent: DQNAgent, monkeypatch, terminated: bool) -> float:
    """Run one update and return the TD target passed to the Huber loss."""
    agent.buffer.add([0.0], 0, 1.0, [0.0], terminated)
    agent.buffer.add([0.0], 0, 1.0, [0.0], terminated)
    captured = {}
    original = dqn_module.F.smooth_l1_loss

    def spy(pred, target, *args, **kwargs):
        captured["target"] = target.clone()
        return original(pred, target, *args, **kwargs)

    monkeypatch.setattr(dqn_module.F, "smooth_l1_loss", spy)
    agent.update()
    return captured["target"][0].item()


def test_dqn_target_uses_max_of_target_network(monkeypatch):
    agent = make_agent()
    set_q(agent.q_net, [0.0, 0.0])
    set_q(agent.target_net, [2.0, 5.0])
    assert td_target(agent, monkeypatch, terminated=False) == pytest.approx(1.0 + 0.9 * 5.0)


def test_double_dqn_target_uses_online_argmax_and_target_value(monkeypatch):
    agent = make_agent(double=True)
    set_q(agent.q_net, [3.0, 1.0])       # online network picks action 0
    set_q(agent.target_net, [2.0, 5.0])  # target network evaluates action 0 -> 2.0
    assert td_target(agent, monkeypatch, terminated=False) == pytest.approx(1.0 + 0.9 * 2.0)


def test_terminal_transition_does_not_bootstrap(monkeypatch):
    agent = make_agent()
    set_q(agent.target_net, [2.0, 5.0])
    assert td_target(agent, monkeypatch, terminated=True) == pytest.approx(1.0)


def test_without_target_network_the_online_network_is_used():
    agent = make_agent(use_target_network=False)
    assert agent.target_net is agent.q_net


# ---------------------------- tabular Q-learning ----------------------------- #
def test_q_learning_update():
    Q = np.zeros((2, 2))
    Q[1] = [0.0, 10.0]
    update_q(Q, (0,), 1, reward=1.0, next_state=(1,), terminated=False, alpha=0.5, gamma=0.9)
    assert Q[0, 1] == pytest.approx(0.5 * (1.0 + 0.9 * 10.0))
    update_q(Q, (0,), 0, reward=1.0, next_state=(1,), terminated=True, alpha=0.5, gamma=0.9)
    assert Q[0, 0] == pytest.approx(0.5)
