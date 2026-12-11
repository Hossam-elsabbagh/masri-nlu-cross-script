from masrinlu.data import save_json
from scripts import report_results


def test_report_merges_historical_and_local_smoke_keys(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    outputs = tmp_path / "outputs"
    monkeypatch.setattr(report_results, "DOCS", docs)
    monkeypatch.setattr(report_results, "OUTPUTS", outputs)
    record = {"configuration": {"mode": "quick", "benchmark": "egyptian"}, "n": 18}
    save_json(docs / "transformer_smoke_results.json", {"camelbert/egyptian": record})
    assert report_results.transformer_records("quick") == [
        (["egyptian", "camelbert"], record)
    ]
    local = outputs / "quick" / "egyptian" / "camelbert" / "metrics.json"
    save_json(local, record)
    assert report_results.transformer_records("quick") == [
        (["egyptian", "camelbert"], record)
    ]
