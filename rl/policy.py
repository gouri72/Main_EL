import numpy as np
from collections import defaultdict


def random_argmax(values, rng):
    """Randomly choose among actions tied for the highest value."""
    values = np.asarray(values)
    candidates = np.flatnonzero(np.isclose(values, np.max(values)))
    return int(rng.choice(candidates))


def get_features(state):
    """Normalize the eight observable state fields and append an intercept."""
    scales = np.array([1, 3, 2, 2, 3, 2, 3, 1], dtype=float)
    x = np.asarray(state, dtype=float) / scales
    return np.append(x, 1.0)


def _normalize_valid_actions(valid_actions, num_actions):
    if valid_actions is None:
        return list(range(num_actions))
    if not valid_actions:
        raise ValueError("No valid actions available.")
    return list(valid_actions)


class TabularQPolicy:
    def __init__(self, num_actions=10, alpha=0.1, gamma=0.9, epsilon=0.1, seed=42):
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.q_table = defaultdict(lambda: np.zeros(num_actions))
        self.frozen = False

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def get_action(self, state, valid_actions=None, is_training=True):
        valid_actions = _normalize_valid_actions(valid_actions, self.num_actions)
        state_key = tuple(state)

        # Masked exploration only when training and unfrozen
        if is_training and not self.frozen and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_actions))

        # Avoid mutating q_table with unseen keys during frozen evaluation
        if is_training and not self.frozen:
            row = self.q_table[state_key]
        else:
            row = self.q_table.get(state_key, np.zeros(self.num_actions))

        q_values = np.full(self.num_actions, -np.inf)
        for a in valid_actions:
            q_values[a] = row[a]

        return random_argmax(q_values, self.rng)

    def update(self, state, action, reward, next_state, done, next_valid_actions=None):
        if self.frozen:
            raise RuntimeError("Cannot call update() while policy is frozen for evaluation.")

        state_key = tuple(state)
        next_state_key = tuple(next_state)

        if not done:
            valid_next = _normalize_valid_actions(next_valid_actions, self.num_actions)
            valid_next_qs = [self.q_table[next_state_key][a] for a in valid_next]
            best_next_q = float(np.max(valid_next_qs))
        else:
            best_next_q = 0.0

        target = reward + self.gamma * best_next_q
        error = target - self.q_table[state_key][action]
        self.q_table[state_key][action] += self.alpha * error


class LinearQPolicy:
    def __init__(self, num_actions=10, feature_dim=9, alpha=0.01,
                 gamma=0.9, epsilon=0.1, seed=42):
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.weights = np.zeros((num_actions, feature_dim))
        self.frozen = False

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def get_action(self, state, valid_actions=None, is_training=True):
        valid_actions = _normalize_valid_actions(valid_actions, self.num_actions)
        features = get_features(state)

        if is_training and not self.frozen and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_actions))

        raw_q = self.weights @ features
        masked_q = np.full(self.num_actions, -np.inf)
        for a in valid_actions:
            masked_q[a] = raw_q[a]

        return random_argmax(masked_q, self.rng)

    def update(self, state, action, reward, next_state, done, next_valid_actions=None):
        if self.frozen:
            raise RuntimeError("Cannot call update() while policy is frozen for evaluation.")

        features = get_features(state)
        next_features = get_features(next_state)

        if not done:
            valid_next = _normalize_valid_actions(next_valid_actions, self.num_actions)
            raw_next_q = self.weights @ next_features
            best_next_q = float(np.max([raw_next_q[a] for a in valid_next]))
        else:
            best_next_q = 0.0

        target = reward + self.gamma * best_next_q
        current = self.weights[action] @ features
        error = target - current
        self.weights[action] += self.alpha * error * features


class LinUCBPolicy:
    def __init__(self, num_actions=10, feature_dim=9,
                 alpha=1.0, seed=42):
        self.num_actions = num_actions
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.A = [np.eye(feature_dim) for _ in range(num_actions)]
        self.b = [np.zeros(feature_dim) for _ in range(num_actions)]
        self.frozen = False

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def get_action(self, state, valid_actions=None, is_training=True):
        valid_actions = _normalize_valid_actions(valid_actions, self.num_actions)
        features = get_features(state)
        scores = np.full(self.num_actions, -np.inf)

        for action in valid_actions:
            inverse = np.linalg.solve(
                self.A[action], np.eye(len(features))
            )
            theta = inverse @ self.b[action]
            score = theta @ features

            if is_training and not self.frozen:
                uncertainty = np.sqrt(
                    max(0.0, features @ inverse @ features)
                )
                score += self.alpha * uncertainty

            scores[action] = score

        return random_argmax(scores, self.rng)

    def update(self, state, action, reward, next_state, done, next_valid_actions=None):
        if self.frozen:
            raise RuntimeError("Cannot call update() while policy is frozen for evaluation.")

        features = get_features(state)
        self.A[action] += np.outer(features, features)
        self.b[action] += reward * features
