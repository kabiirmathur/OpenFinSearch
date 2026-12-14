import json

from harness.runner import done_runs


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_resume_retries_only_answers_whose_every_search_failed(tmp_path):
    rows = [{"question_id": "a", "vendor": "x", "repeat": 0, "correct": True},
            {"question_id": "b", "vendor": "x", "repeat": 0, "correct": False, "vendor_error": True}]
    write(tmp_path / "results.jsonl", rows)
    assert done_runs(tmp_path) == {("a", "x", 0), ("b", "x", 0)}          # plain resume keeps both
    assert done_runs(tmp_path, retry_vendor_errors=True) == {("a", "x", 0)}
    kept = [json.loads(line) for line in open(tmp_path / "results.jsonl")]
    assert [r["question_id"] for r in kept] == ["a"]                       # the failed row is gone from the file
    backups = list(tmp_path.glob("results.before_vendor_retry_*.jsonl"))
    assert len(backups) == 1 and len(backups[0].read_text().splitlines()) == 2


def test_model_baseline_run(tmp_path, monkeypatch):
    """no_search with --model: no search API key needed, no warm-up, every row on that model and priced as it."""
    from types import SimpleNamespace as NS

    from harness import config, runner

    class Model:
        responses = None

        def __init__(self):
            self.responses, self.models = self, []

        def create(self, **kw):
            self.models.append(kw["model"])
            return NS(output=[], output_text="Answer: 1", usage=NS(input_tokens=1_000_000, output_tokens=0,
                      output_tokens_details=NS(reasoning_tokens=0), input_tokens_details=NS(cached_tokens=0)))

    model = Model()
    monkeypatch.setattr(runner, "agent_client", lambda: model)
    monkeypatch.setattr(runner, "judge_client", lambda: None)
    monkeypatch.setattr(runner, "judge", lambda c, q, a: {"correct": True, "reason": ""})
    monkeypatch.setattr(runner, "warm_up", lambda keys: (_ for _ in ()).throw(AssertionError("no warm-up")))
    runner.check_env(["no_search", "openai_web_search"])
    qs = [{"id": "a", "question": "Q?", "answer": "1", "search": "single", "task": "historical-lookup"},
          {"id": "m", "question": "Q?", "answer": "1", "search": "multi", "task": "multi-hop-lookup"}]
    runner.run(qs, ["no_search"], out_dir=tmp_path, repeats=1, mode="search", today="2026-12-01", data_label="t",
               warm=False, model="gpt-6.3-astra")
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert set(model.models) == {"gpt-6.3-astra"} and len(rows) == 2
    assert all(r["llm_cost_usd"] == config.PRICES["gpt-6.3-astra"][0] and r["over_budget"] is False for r in rows)
    assert json.loads((tmp_path / "manifest.json").read_text())["model"] == "gpt-6.3-astra"
