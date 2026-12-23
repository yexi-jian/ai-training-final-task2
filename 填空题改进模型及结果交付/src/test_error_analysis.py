"""Error/fix/break analysis for fill-blank systems (dev and test)."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PREDICTIONS, PROCESSED, RESULTS, PROJECT, read_jsonl, write_json
from scoring import score_fill_prediction

BASELINE_DIR = PROJECT.parent / "填空题一代模型及结果交付"


def load_jsonl_preds(path: Path):
    return {r["id"]: r for r in read_jsonl(path)}


def load_official_preds(path: Path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {r["id"]: r for r in doc["predictions"]}


def analyze(system: str, preds: dict, labels: dict, base_preds: dict | None = None):
    rows = []
    reasons = Counter()
    by_blank = {"1": Counter(), "multi": Counter()}
    by_subject = {}
    for qid, lab in labels.items():
        accepted = lab.get("accepted_per_blank") or []
        subject = lab.get("subject")
        rec = preds.get(qid) or {}
        pred = rec.get("prediction")
        score, reason, _ = score_fill_prediction(pred, accepted, subject)
        reason = "correct" if score == 1 else reason
        reasons[reason] += 1
        key = "1" if int(lab["blank_count"]) == 1 else "multi"
        by_blank[key]["n"] += 1
        by_blank[key]["valid"] += int(score is not None)
        by_blank[key]["correct"] += int(score == 1)
        subj = by_subject.setdefault(subject, Counter())
        subj["n"] += 1
        subj["valid"] += int(score is not None)
        subj["correct"] += int(score == 1)
        rows.append({
            "id": qid, "subject": subject, "school_stage": lab.get("school_stage"),
            "blank_count": int(lab["blank_count"]),
            "canonical": lab.get("canonical_prediction") or [a[0] if a else "" for a in accepted],
            "prediction": pred, "score": score, "reason": reason,
            "raw_generation": rec.get("raw_generation"),
        })
    out = {
        "system": system,
        "n": len(labels),
        "valid": sum(1 for r in rows if r["score"] is not None),
        "correct": sum(1 for r in rows if r["score"] == 1),
        "reasons": dict(reasons),
        "by_blank_count": {k: dict(v) for k, v in by_blank.items()},
        "by_subject": {k: dict(v) for k, v in by_subject.items()},
    }
    if base_preds is not None:
        base_by_id = {r["id"]: r for r in base_preds}
        base_corr = {r["id"] for r in base_preds if r["score"] == 1}
        sys_corr = {r["id"] for r in rows if r["score"] == 1}
        out["vs_baseline"] = {
            "both_correct": len(base_corr & sys_corr),
            "fixed": len(sys_corr - base_corr),
            "broken": len(base_corr - sys_corr),
            "fixed_ids": sorted(sys_corr - base_corr),
            "broken_ids": sorted(base_corr - sys_corr),
        }
        details = {}
        for qid in sorted((sys_corr - base_corr) | (base_corr - sys_corr)):
            r = next(x for x in rows if x["id"] == qid)
            b = base_by_id[qid]
            details[qid] = {
                "change": "fixed" if qid in sys_corr - base_corr else "broken",
                "subject": r["subject"], "blank_count": r["blank_count"],
                "canonical": r["canonical"], "baseline_prediction": b.get("prediction"),
                "baseline_reason": b.get("reason"), "new_prediction": r["prediction"],
                "new_reason": r["reason"],
            }
        out["vs_baseline"]["details"] = details
    return out, rows


def main():
    # ---- test ----
    test_labels = {r["id"]: r for r in read_jsonl(PROCESSED / "fill_test_labels.jsonl")}
    official_meta = {r["id"]: r for r in read_jsonl(PROCESSED / "official_test_meta.jsonl")}
    for qid, lab in test_labels.items():
        m = official_meta.get(qid, {})
        lab["subject"] = m.get("subject", lab.get("subject"))
        lab["school_stage"] = m.get("school_stage", lab.get("school_stage"))
    base_official = load_official_preds(
        BASELINE_DIR / "predictions" / "Predictions_mt5-base-zh-fill_run01.json")
    base_preds = []
    for qid, lab in test_labels.items():
        rec = base_official.get(qid) or {}
        score, reason, _ = score_fill_prediction(
            rec.get("prediction"), lab.get("accepted_per_blank"), lab.get("subject"))
        base_preds.append({"id": qid, "prediction": rec.get("prediction"),
                           "score": score, "reason": reason})

    test_systems = {
        "baseline": None,  # filled directly from official
    }
    for name in ("fb_s7", "fb_reg", "synth", "plain", "plain_synth"):
        test_systems[name] = load_jsonl_preds(PREDICTIONS / f"fill_test_pred_{name}.jsonl")
    for name in ("ens_eq_s7_reg_plain_synth", "ens_w_s7_reg_plain_synth2",
                 "ens_w_s7_reg_plain_synth2_plainsynth2", "ens_eq_5",
                 "ens_w_base_s7_reg_plain_synth2"):
        test_systems[name] = load_jsonl_preds(PREDICTIONS / f"fill_test_abl_{name}.jsonl")

    test_out = {}
    base_rows = None
    for name, preds in test_systems.items():
        if name == "baseline":
            rows = []
            for qid, lab in test_labels.items():
                rec = base_official.get(qid) or {}
                score, reason, _ = score_fill_prediction(
                    rec.get("prediction"), lab.get("accepted_per_blank"), lab.get("subject"))
                rows.append({"id": qid, "score": score,
                             "reason": "correct" if score == 1 else reason,
                             "prediction": rec.get("prediction")})
            # analyze via accepted labels using baseline rows
            sys_out, detail_rows = analyze("baseline", {
                r["id"]: {"prediction": r["prediction"]} for r in rows}, test_labels)
            base_rows = detail_rows
            out = sys_out
        else:
            out, _ = analyze(name, preds, test_labels, base_preds=base_rows if name else None)
        test_out[name] = out
    write_json(RESULTS / "test_error_analysis.json", test_out)

    # ---- dev ----
    dev_labels = {r["id"]: r for r in read_jsonl(PROCESSED / "fill_dev.jsonl")}
    dev_base = load_jsonl_preds(RESULTS / "dev_baseline.pred.jsonl")
    base_analyzed, base_dev_rows = analyze("baseline", dev_base, dev_labels)
    dev_out = {"baseline": base_analyzed}
    for name in ("fb_s7", "fb_s123", "fb_reg", "synth", "plain", "plain_synth"):
        p = RESULTS / f"dev_{name}.pred.jsonl"
        if p.exists():
            out, _ = analyze(name, load_jsonl_preds(p), dev_labels, base_preds=base_dev_rows)
            dev_out[name] = out
    for p in sorted(RESULTS.glob("dev_soup_*.pred.jsonl")) + sorted(RESULTS.glob("dev_ens_*.pred.jsonl")):
        name = p.name[len("dev_"):-len(".pred.jsonl")]
        out, _ = analyze(name, load_jsonl_preds(p), dev_labels, base_preds=base_dev_rows)
        dev_out[name] = out
    write_json(RESULTS / "dev_error_analysis.json", dev_out)

    def table(d):
        print(f"{'system':34s} {'n':>4s} {'valid':>5s} {'correct':>7s} {'single_c':>8s} {'multi_v':>7s} {'fixed':>5s} {'broken':>6s}")
        for name, o in d.items():
            vb = o["vs_baseline"] if "vs_baseline" in o else {}
            b1 = o["by_blank_count"].get("1", {})
            bm = o["by_blank_count"].get("multi", {})
            print(f"{name:34s} {o['n']:4d} {o['valid']:5d} {o['correct']:7d} "
                  f"{b1.get('correct', 0):8d} {bm.get('valid', 0):7d} "
                  f"{vb.get('fixed', '-')!s:>5s} {vb.get('broken', '-')!s:>6s}")
    print("=== TEST ===")
    table(test_out)
    print("=== DEV (subset) ===")
    table({k: v for k, v in dev_out.items() if k in ("baseline", "fb_s7", "fb_s123", "fb_reg", "synth", "plain", "plain_synth", "ens_w_s7_reg_plain_synth2", "ens_w_base_s7_reg_plain_synth2", "soup_f1_s7_reg", "soup_all4")})

    print("=== TEST plain vs baseline details ===")
    d = test_out["plain"]["vs_baseline"]
    print(json.dumps({"fixed": d["fixed"], "broken": d["broken"], "details": d["details"]},
                     ensure_ascii=False, indent=2))
    print("=== TEST reasons ===")
    for name in ("baseline", "fb_s7", "fb_reg", "synth", "plain", "plain_synth",
                 "ens_w_s7_reg_plain_synth2", "ens_w_base_s7_reg_plain_synth2"):
        print(name, test_out[name]["reasons"], test_out[name]["by_subject"])


if __name__ == "__main__":
    main()
