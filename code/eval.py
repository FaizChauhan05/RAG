import json
from retriever import search

with open("eval.json") as f:
    eval_data = json.load(f)

hits_at_5 = 0
mrr_total = 0.0

for item in eval_data:
    results = search(item["question"], top_k=5)
    found_rank = None

    for rank, hit in enumerate(results, start=1):
        meta = hit["metadata"]
        if meta["filename"] == item["paper"] and meta["page"] == item["page"]:
            found_rank = rank
            break

    if found_rank:
        hits_at_5 += 1
        mrr_total += 1.0 / found_rank
        print(f"[HIT #{found_rank}] {item['id']} ({item['paper']} p.{item['page']})")
    else:
        print(f"[MISS]   {item['id']} ({item['paper']} p.{item['page']})")

n = len(eval_data)
print(f"\nHit Rate@5: {hits_at_5}/{n} ({hits_at_5/n:.1%})")
print(f"MRR@5:      {mrr_total/n:.3f}")