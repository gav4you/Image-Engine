"""Run-local negative cache and selection against a verified incumbent."""


class RejectedCards:
    """A score that missed the threshold cannot win as the incumbent improves.

    Only reuse clean, in-bounds misses under the search's independent-card
    assumption. Never accept a winner from this cache.
    """
    def __init__(self):
        self.scores = {}
        self.hits = []

    @staticmethod
    def key(name, state, patch):
        return name, tuple(sorted((state | patch).items()))

    def remember(self, name, state, patch, value):
        self.scores[self.key(name, state, patch)] = value

    def filter(self, name, state, choices, best, threshold, stage):
        remaining = []
        for label, patch in choices:
            value = self.scores.get(self.key(name, state, patch))
            if value is None or value <= best - threshold:
                remaining.append((label, patch))
            else:
                self.hits.append(dict(card=name, proposal=label, stage=stage,
                                      patch=patch, score=value, incumbent=best))
        return remaining


def restore(state, scores, baseline, trace):
    if not baseline:
        return
    if set(scores) != set(baseline['end']) or set(scores) != set(baseline['rules']):
        raise ValueError('Incompatible baseline cards')
    trace['raw_guided_scores'] = scores.copy()
    trace['fallback_cards'] = []
    for name, previous in baseline['end'].items():
        if scores[name] > previous:
            trace['fallback_cards'].append(name)
            state[name] = baseline['rules'][name].copy()
            scores[name] = previous
