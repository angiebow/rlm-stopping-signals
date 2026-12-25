import math

from stopping_signals.mlx_client import MLXChat, parse_completion
from stopping_signals.mnli import cluster
from stopping_signals.probes import draft_messages, ptrue_messages, se_messages
from stopping_signals.scoring import exact_match


FIXTURE = {
    "choices": [{
        "message": {"role": "assistant", "content": "Yes"},
        "logprobs": {"content": [{
            "token": "Yes", "logprob": math.log(0.6),
            "top_logprobs": [{"token": "Yes", "logprob": math.log(0.6)},
                             {"token": "No", "logprob": math.log(0.2)}],
        }]},
    }],
    "usage": {"completion_tokens": 1},
}


def test_parse_completion_reads_text_probs_and_alternatives():
    c = parse_completion(FIXTURE)
    assert c.text == "Yes" and c.completion_tokens == 1
    assert math.isclose(c.tokens[0].prob, 0.6)
    assert math.isclose(c.tokens[0].top["No"], 0.2)


def test_client_sends_logprob_request_and_parses():
    seen = {}

    def transport(url, body):
        seen["url"], seen["body"] = url, body
        return FIXTURE

    chat = MLXChat("http://localhost:8080/v1", "m", transport=transport)
    out = chat.complete([{"role": "user", "content": "x"}], max_tokens=1)
    assert seen["url"] == "http://localhost:8080/v1/chat/completions"
    assert seen["body"]["logprobs"] is True and seen["body"]["top_logprobs"] == 5
    assert out.text == "Yes"


def test_probe_messages_do_not_mutate_history():
    hist = [{"role": "user", "content": "ctx"}]
    draft_messages(hist)
    ptrue_messages(hist, "Paris")
    se_messages(hist)
    assert hist == [{"role": "user", "content": "ctx"}]


def test_ptrue_messages_contain_draft_and_question():
    msgs = ptrue_messages([], "Paris")
    assert msgs[1]["content"] == "Paris"
    assert "Yes or No" in msgs[2]["content"]


def test_cluster_groups_bidirectional_entailment():
    def entails(a, b):
        return a.lower() == b.lower() or {a, b} == {"Paris", "paris, france"}

    labels = cluster(["Paris", "paris", "London", "UNKNOWN", "paris, france", "UNKNOWN"], entails)
    assert labels[0] == labels[1] == labels[4]
    assert labels[2] != labels[0]
    assert labels[3] == labels[5]


def test_exact_match_normalises():
    assert exact_match("The Paris.", ["paris"])
    assert not exact_match("Lyon", ["paris"])
