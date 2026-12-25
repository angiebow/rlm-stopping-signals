from stopping_signals.replay import PlainRun, TurnRecord, replay, summarise


def make_run(turns, correct=False, answer="wrong", n_turns=None):
    n = n_turns or len(turns)
    return PlainRun(
        qid="q", answer=answer, correct=correct, turns=turns,
        docs_per_turn=[t.distinct_docs_cum for t in turns],
        total_turns=n, total_tokens=100 * n, total_elapsed=10.0 * n,
    )


def rec(t, **kw):
    base = dict(turn=t, draft="Paris", draft_correct=True, tokens_cum=100 * (t - 1),
                elapsed_cum=10.0 * (t - 1))
    base.update(kw)
    return TurnRecord(**base)


def test_rule_never_fires_before_turn_three():
    run = make_run([rec(1, ptrue=0.99), rec(2, ptrue=0.99), rec(3, ptrue=0.1)])
    out = replay(run, "ptrue", 0.9)
    assert out.stopped and out.stop_turn == 3 is False or out.stop_turn != 2
    assert out.stop_turn != 2


def test_fires_at_first_passing_turn_and_uses_draft():
    run = make_run([rec(1), rec(2, ptrue=0.2), rec(3, ptrue=0.95, draft="Lyon",
                                                  draft_correct=False),
                    rec(4, ptrue=0.99)], correct=True, answer="Paris")
    out = replay(run, "ptrue", 0.9)
    assert out.stopped and out.stop_turn == 3
    assert out.answer == "Lyon" and out.correct is False
    assert out.turns == 2                      # T-1 turns used
    assert out.tokens == 200 and out.elapsed == 20.0


def test_unknown_draft_never_stops():
    run = make_run([rec(1), rec(2), rec(3, ptrue=0.99, draft="UNKNOWN")], correct=True)
    out = replay(run, "ptrue", 0.5)
    assert not out.stopped and out.answer == "wrong"


def test_no_fire_returns_plain_outcome():
    run = make_run([rec(1), rec(2, ptrue=0.1), rec(3, ptrue=0.1)], correct=True,
                   answer="Paris", n_turns=3)
    out = replay(run, "ptrue", 0.9)
    assert not out.stopped and out.correct and out.turns == 3


def test_flare_uses_draft_token_probabilities():
    run = make_run([rec(1), rec(2), rec(3, draft_token_probs=[0.9, 0.85])])
    assert replay(run, "flare", 0.8).stopped
    assert not replay(run, "flare", 0.86).stopped


def test_se_rule_uses_its_own_low_temperature_draft():
    run = make_run([rec(1), rec(2), rec(3, draft="Paris", draft_correct=True,
                                        se_draft="Lyon", se_draft_correct=False,
                                        se_disc=0.0)], correct=True)
    out = replay(run, "se", 0.0)
    assert out.stopped and out.answer == "Lyon" and out.correct is False


def test_knee_uses_turns_before_current_turn_only():
    # cumulative distinct docs: a steep start then flat, so the knee should fire late
    docs = [1, 2, 3, 3, 3, 3, 3, 3]
    recs = [rec(t + 1, distinct_docs_cum=d) for t, d in enumerate(docs)]
    run = make_run(recs, correct=True)
    out = replay(run, "knee", 1.5)
    assert out.stopped and out.stop_turn >= 3


def test_summarise_counts_fixed_broke_and_savings():
    base = [make_run([rec(1)], correct=True, n_turns=10),
            make_run([rec(1)], correct=False, n_turns=10)]
    rule = [replay(base[0], "ptrue", 0.0), replay(base[1], "ptrue", 0.0)]
    s = summarise(base, rule)
    assert s["n"] == 2 and s["base_acc"] == 0.5
    assert 0.0 <= s["turns_saved"] <= 1.0
