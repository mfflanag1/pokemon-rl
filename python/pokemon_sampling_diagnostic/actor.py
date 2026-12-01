"""Frozen structured actor with original stochastic or distribution-greedy choice."""
import jax
import jax.numpy as jnp
import numpy as np

from pokemon_full.policy import distribution
from pokemon_structured_policy.actor import batched_actor as stochastic_actor
from pokemon_structured_policy.features import encode_packed, FEATURES
from pokemon_structured_policy.network import forward

MODES = ('stochastic', 'greedy')


def greedy_from_logits(logits, mask):
    """Lowest-slot argmax of the original finite-word distribution, not logits."""
    probabilities, _ = distribution(logits, mask)
    actions = jnp.argmax(jnp.where(mask, probabilities, -jnp.inf), axis=1)
    return jnp.where(mask.any(1), actions, -1).astype(jnp.int32)


@jax.jit
def infer_greedy(parameters, x, mask):
    logits, values = forward(parameters, x)
    # The behavior distribution is deterministic; its selected-action logp is 0.
    return greedy_from_logits(logits, mask), jnp.zeros(len(mask), jnp.float32), values


def batched_actor(parameters, players, histories, seeds, counters, capacity, catalog, mode):
    if mode not in MODES:
        raise ValueError('Unknown F42 action-selection mode')
    if mode == 'stochastic':
        return stochastic_actor(parameters, players, histories, seeds, counters, capacity, catalog)
    n = len(players)
    if type(capacity) is not int or not 0 < n <= capacity or any(len(v) != n for v in [histories, seeds, counters]):
        raise ValueError('F42 actor batch shape')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           or not 0 <= int(v) < 2**32 for v in [*seeds, *counters]):
        raise ValueError('F42 actor seed/counter')
    x = np.zeros((capacity, FEATURES), np.float32)
    mask = np.zeros((capacity, 14), bool)
    for i, (player, history) in enumerate(zip(players, histories)):
        x[i], mask[i] = encode_packed(player, catalog, history)
    actions, logp, values = map(np.asarray, infer_greedy(parameters, x, mask))
    if not np.isfinite(logp).all() or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('F42 actor finite range')
    for i in range(n):
        if mask[i].any():
            if not 0 <= actions[i] < 14 or not mask[i, actions[i]]:
                raise ValueError('Illegal F42 actor action')
        elif actions[i] != -1 or logp[i] != 0:
            raise ValueError('F42 waiting actor')
    return [(x[i].copy(), mask[i].copy(), int(actions[i]), float(logp[i]), float(values[i])) for i in range(n)]
