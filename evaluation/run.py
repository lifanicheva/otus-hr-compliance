import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
API = "http://127.0.0.1:8000"


def post(path, payload, *, raw=False):
    request = Request(
        API + path, data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=540) as response:
        return response.read() if raw else json.load(response)


def main():
    rows = []
    for case in json.loads((ROOT / "cases.json").read_text(encoding="utf-8")):
        start = perf_counter()
        answer = post("/v1/ask", {"question": case["question"], "on_date": case["on_date"]})
        elapsed = (perf_counter() - start) * 1000
        found = {x["id"] for x in answer["citations"]}
        gold = set(case["sources"])
        rows.append({
            "id": case["id"], "status": answer["status"], "expected": case["status"],
            "status_ok": answer["status"] == case["status"],
            "sources_ok": gold.issubset(found) if gold else not found,
            "latency_ms": round(elapsed, 1), "attempts": answer["attempts"],
            "trace_id": answer["trace_id"], "citations": sorted(found),
            "answer": answer["answer"], "search_log": answer["search_log"],
            "citation_details": answer["citations"],
        })
    hr_checks = []
    for name, key, expected in [
        ("vacation", "vacation_days", 6), ("trip", "per_diem_rub", "3300.00"),
        ("sick", "gross_total_rub", "20712.33"),
    ]:
        path = ROOT.parent / "hr_core" / "examples" / f"{name}.json"
        payload = {"request": json.loads(path.read_text(encoding="utf-8"))}
        result = post("/v1/hr", payload)
        assert result.get(key) == expected, (name, key, result)
        draft_ok = None
        if name != "sick":
            draft_ok = post("/v1/hr/draft", payload, raw=True).startswith(b"PK")
            assert draft_ok, name
        hr_checks.append({"scenario": name, "field": key, "actual": result[key], "docx_ok": draft_ok})
    report = {"runs": rows, "hr_checks": hr_checks, "joint_accuracy": mean(x["status_ok"] and x["sources_ok"] for x in rows),
              "mean_latency_ms": round(mean(x["latency_ms"] for x in rows), 1)}
    Path("evaluation-results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["joint_accuracy"] != 1:
        raise SystemExit("Есть расхождения с эталоном. Проверьте JSON и связанные трейсы.")


if __name__ == "__main__":
    main()
