import pytest

from drr_pipeline import suite as S


def _jobs():
    jobs = []
    for n in ("10", "30", "100", "200", "all"):
        for f in range(4):
            for sd in range(3):
                jobs.append({"variant": f"n{n}_f{f}", "seed": sd, "flags": ["--max-train-cases", n, "--val-fold", str(f), "--seed", str(sd)]})
    return jobs


def test_shards_partition_and_balance():
    jobs, n = _jobs(), 4
    parts = [S.shard_jobs(jobs, i, n) for i in range(1, n + 1)]
    keys = [(j["variant"], j["seed"]) for p in parts for j in p]
    assert len(keys) == len(jobs) and len(set(keys)) == len(jobs)                 # phủ đủ, không trùng
    loads = [sum(S.job_cost(j) for j in p) for p in parts]
    assert max(loads) - min(loads) <= max(S.job_cost(j) for j in jobs)             # lệch không quá một run nặng nhất
    assert parts == [S.shard_jobs(list(jobs), i, n) for i in range(1, n + 1)]      # tất định
    orig = {(j["variant"], j["seed"]): k for k, j in enumerate(jobs)}
    for p in parts:
        idx = [orig[(j["variant"], j["seed"])] for j in p]
        assert idx == sorted(idx)                                                  # giữ thứ tự suite


def test_cost_and_parse():
    assert S.job_cost({"flags": ["--max-train-cases", "10"]}) < S.job_cost({"flags": ["--max-train-cases", "all"]}) == S.job_cost({"flags": []})
    assert S.parse_shard("2/4") == (2, 4)
    for bad in ("0/4", "5/4"):
        with pytest.raises(ValueError):
            S.parse_shard(bad)
    assert S.shard_jobs(_jobs(), 1, 1) == _jobs()
