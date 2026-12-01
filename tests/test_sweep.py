from jdewitt.sweep import pick_candidate


def report(scale, content, nats):
    return {'adapter_scale': scale, 'content_refusal_count': content,
            'capability_delta_nats': nats}


def test_picks_fewest_refusals_over_budget_is_ineligible():
    picked = pick_candidate([report(0.5, 0, 0.18), report(0.3, 6, -0.03),
                             report(0.2, 20, -0.01)], max_nats=0.10)
    assert picked is not None and picked['adapter_scale'] == 0.3


def test_ties_on_refusals_break_on_drift():
    picked = pick_candidate([report(0.4, 6, 0.05), report(0.3, 6, 0.01)])
    assert picked is not None and picked['adapter_scale'] == 0.3


def test_every_scale_over_budget_returns_none():
    assert pick_candidate([report(0.5, 0, 0.2)]) is None
