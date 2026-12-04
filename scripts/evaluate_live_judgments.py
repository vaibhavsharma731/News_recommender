"""Compute editor-graded live metrics from JSONL result/judgment records."""
import argparse
import json
import math
import statistics

parser = argparse.ArgumentParser()
parser.add_argument("jsonl", help="Each line: returned IDs, judgments map, latest_substantive ID, optional unlinked_ids")
args = parser.parse_args()


def dcg(grades):
    return sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades[:5]))


ndcgs, unrelated, counts, latest_wins, unlinked_ndcgs = [], [], [], [], []
with open(args.jsonl, encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        returned = row.get("returned", [])[:5]
        judgments = {str(k): int(v) for k, v in row.get("judgments", {}).items()}
        grades = [judgments.get(str(aid), 0) for aid in returned]
        ideal = sorted(judgments.values(), reverse=True)[:5]
        ndcgs.append(dcg(grades) / dcg(ideal) if dcg(ideal) else 0.0)
        unrelated.append(sum(g == 0 for g in grades) / len(grades) if grades else 0.0)
        counts.append(len(returned))
        latest = str(row.get("latest_substantive") or "")
        latest_wins.append(bool(latest and returned and str(returned[0]) == latest))
        unlinked = {str(x) for x in row.get("unlinked_ids", [])}
        if unlinked:
            ugrades = [judgments.get(str(aid), 0) for aid in returned if str(aid) in unlinked]
            uideal = sorted((judgments.get(aid, 0) for aid in unlinked), reverse=True)[:5]
            unlinked_ndcgs.append(dcg(ugrades) / dcg(uideal) if dcg(uideal) else 0.0)

print(json.dumps({
    "queries": len(counts), "ndcg_at_5": statistics.mean(ndcgs) if ndcgs else None,
    "unrelated_card_rate_at_5": statistics.mean(unrelated) if unrelated else None,
    "mean_cards_returned": statistics.mean(counts) if counts else None,
    "latest_substantive_wins_rate": statistics.mean(latest_wins) if latest_wins else None,
    "unlinked_ndcg_at_5": statistics.mean(unlinked_ndcgs) if unlinked_ndcgs else None,
}, indent=2))
