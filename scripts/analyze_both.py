import json

with open('results/bare_2507_1000_eval.json') as f:
    bare = json.load(f)
with open('results/drift_2507_1000_eval.json') as f:
    drift = json.load(f)

bare_items = bare['items']
drift_items = drift['items']

def stats(items, label):
    f1_zero = sum(1 for x in items if x['f1'] == 0)
    f1_perfect = sum(1 for x in items if x['f1'] == 1.0)
    pred_zero = sum(1 for x in items if x['pred_count'] == 0)
    over_pred = sum(1 for x in items if x['pred_count'] > x['gold_count'])
    fea_1 = sum(1 for x in items if x['first_error_accuracy'] == 1.0)
    n = len(items)

    buckets = [0, 0, 0, 0, 0, 0]
    for x in items:
        f = x['f1']
        if f == 0: buckets[0] += 1
        elif f < 0.25: buckets[1] += 1
        elif f < 0.5: buckets[2] += 1
        elif f < 0.75: buckets[3] += 1
        elif f < 1.0: buckets[4] += 1
        else: buckets[5] += 1

    print("=== " + label + " ===")
    print("F1=0:", f1_zero, str(round(100*f1_zero/n,1)) + "%")
    print("F1=1.0:", f1_perfect, str(round(100*f1_perfect/n,1)) + "%")
    print("pred_count=0:", pred_zero, str(round(100*pred_zero/n,1)) + "%")
    print("over-predicted:", over_pred, str(round(100*over_pred/n,1)) + "%")
    print("FEA=1.0:", fea_1, str(round(100*fea_1/n,1)) + "%")
    labels = ["F1=0", "0<F1<0.25", "0.25<=F1<0.5", "0.5<=F1<0.75", "0.75<=F1<1.0", "F1=1.0"]
    for i, (l, b) in enumerate(zip(labels, buckets)):
        print("  " + l + ": " + str(b) + " (" + str(round(100*b/n,1)) + "%)")
    print()

stats(bare_items, "BARE 2507 n=1000")
stats(drift_items, "DRIFT 2507 n=1000")

print("=== RANGE CHECK cases 150-220 ===")
bare_zeros_range = sum(1 for x in bare_items[150:220] if x['f1'] == 0)
drift_zeros_range = sum(1 for x in drift_items[150:220] if x['f1'] == 0)
print("BARE cases 150-220 with F1=0:", bare_zeros_range, "/70")
print("DRIFT cases 150-220 with F1=0:", drift_zeros_range, "/70")
print()

print("=== PAIRWISE COMPARISON ===")
bare_wins = 0
drift_wins = 0
ties = 0
for b, d in zip(bare_items, drift_items):
    if d['f1'] > b['f1']:
        drift_wins += 1
    elif b['f1'] > d['f1']:
        bare_wins += 1
    else:
        ties += 1
print("DRIFT > BARE:", drift_wins, "cases")
print("BARE > DRIFT:", bare_wins, "cases")
print("Tied:", ties, "cases")
print()

print("=== AVG F1 BY GOLD_COUNT ===")
by_gold_bare = {}
by_gold_drift = {}
for b, d in zip(bare_items, drift_items):
    g = b['gold_count']
    if g not in by_gold_bare:
        by_gold_bare[g] = []
        by_gold_drift[g] = []
    by_gold_bare[g].append(b['f1'])
    by_gold_drift[g].append(d['f1'])

print("gold_count | n | bare_F1 | drift_F1 | gap")
for k in sorted(by_gold_bare.keys())[:10]:
    bv = by_gold_bare[k]
    dv = by_gold_drift[k]
    n = len(bv)
    bmean = round(sum(bv)/n, 3)
    dmean = round(sum(dv)/n, 3)
    gap = round(dmean - bmean, 3)
    print("  gold=" + str(k) + " | n=" + str(n) + " | bare=" + str(bmean) + " | drift=" + str(dmean) + " | gap=+" + str(gap))
print()

print("=== DELTA F1 per case (drift - bare) ===")
deltas = [d['f1'] - b['f1'] for b, d in zip(bare_items, drift_items)]
mean_delta = sum(deltas)/len(deltas)
pos_delta = sum(1 for x in deltas if x > 0)
neg_delta = sum(1 for x in deltas if x < 0)
zero_delta = sum(1 for x in deltas if x == 0)
print("Mean delta:", round(mean_delta, 4))
print("delta > 0 (DRIFT better):", pos_delta)
print("delta < 0 (BARE better):", neg_delta)
print("delta = 0 (equal):", zero_delta)
