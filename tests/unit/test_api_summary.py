from dllm_planners.api.summary import derive_summary


def tok(id_, conf):
    return {"id": id_, "conf": conf}


def test_content_tokens_exclude_stop_ids_and_the_mean_uses_them_only():
    tokens = [tok(5, 0.5), tok(6, 0.25), tok(30, 0.9)]
    summary = derive_summary(tokens, [], stop_ids=(30,))
    assert summary.content_tokens == 2
    assert summary.mean_chosen_conf == 0.375


def test_forced_reveals_count_only_adapter_forced_reasons_over_every_step():
    rows = [
        {"why": ["forced:commit_argmax", "topk"]},
        {"why": ["forced_min"]},
        {"why": ["forced:prefill_argmax"]},
    ]
    assert derive_summary([], rows, stop_ids=()).forced_reveals == 2


def test_no_content_tokens_means_no_mean():
    summary = derive_summary([tok(30, 0.9)], [], stop_ids=(30,))
    assert summary.mean_chosen_conf is None
    assert summary.content_tokens == 0
