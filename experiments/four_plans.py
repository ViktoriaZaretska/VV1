"""Reproduce the four synthetic VV1 plans from the manuscript.

Only simulated participants; does not measure real training efficacy.
Uses the same per-profile seeds and random-draw order as sim.py.
"""
import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean, stdev

PLANS = ((6, 2), (6, 5), (60, 2), (60, 5))


def simulate_pairwise_mean(seed: int, profiles: int, repeats: int) -> float:
    if profiles <= 0 or profiles % 6 != 0 or repeats <= 0:
        raise ValueError("profiles must be a positive multiple of 6, repeats > 0")
    per_stratum = profiles // 6
    differences = []
    for level, base in enumerate((0.25, 0.5, 0.75)):
        for index in range(per_stratum):
            rng = random.Random(f"{seed}/{level}/{index}")
            center = round(base + rng.uniform(-0.04, 0.04), 5)
            gap = round(rng.uniform(0.08, 0.16), 5)
            for sign, weak in ((1, "node"), (-1, "edge")):
                profile_id = f"L{level + 1}-{weak}-{index:02}"
                initial = [round(center - sign * gap, 5), round(center + sign * gap, 5)]
                outcomes = {"A0": [], "A1": [], "A2": []}
                for rep in range(repeats):
                    key = f"{seed}/{profile_id}/{rep}"
                    for arm in outcomes:
                        arm_rng = random.Random(key)
                        state = initial.copy()

                        def assess():
                            total = 0
                            for task in range(4):
                                total += sum(arm_rng.random() < state[j % 2]
                                             for j in range(10))
                            return total / 40

                        assess()  # Y0; preserve random-number consumption
                        for step in range(12):
                            target = step % 2
                            if arm == "A2":
                                target = state.index(min(state))
                            rate = arm_rng.uniform(0.025, 0.095)
                            state[target] += rate * (1 - state[target])
                        assess()  # Y1; preserve random-number consumption
                        retention = arm_rng.uniform(0.55, 0.90)
                        state = [x + retention * (y - x) for x, y in zip(initial, state)]
                        outcomes[arm].append(assess())  # Y2
                differences.append(mean(outcomes["A2"]) - mean(outcomes["A1"]))
    return mean(differences)


def summarize(seed_start=0, series_count=100):
    if series_count < 2:
        raise ValueError("At least two series required for sample stdev")
    rows = []
    per_series = []
    for profiles, repeats in PLANS:
        measurements = [simulate_pairwise_mean(seed, profiles, repeats) * 100
                        for seed in range(seed_start, seed_start + series_count)]
        positives = sum(x > 1e-10 for x in measurements)
        negatives = sum(x < -1e-10 for x in measurements)
        zeros = series_count - positives - negatives
        rows.append(dict(profiles=profiles, repeats=repeats, trajectories_per_series=3 * profiles * repeats,
                         series=series_count, mean_pp=mean(measurements), sample_std_pp=stdev(measurements),
                         positive=positives, zero=zeros, negative=negatives))
        per_series.extend(dict(profiles=profiles, repeats=repeats, seed=seed_start + i, difference_pp=value)
                          for i, value in enumerate(measurements))
    return rows, per_series


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--series", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("local/four_plans"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, series = summarize(args.seed_start, args.series)
    write_csv(args.out / "four_plans_summary.csv", rows)
    write_csv(args.out / "four_plans_series.csv", series)
    total = sum(r["trajectories_per_series"] * r["series"] for r in rows)
    metadata = dict(synthetic=True, seed_start=args.seed_start, series_per_plan=args.series,
                    trajectories=total, use_of_llm=False, use_of_sdns=False, human_subjects=False)
    (args.out / "four_plans_run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Plan   Traj/series  Mean, pp   Sample SD, pp  Sign +/0/-")
    for r in rows:
        print(f"{r['profiles']:2d}x{r['repeats']}    {r['trajectories_per_series']:4d}         "
              f"{r['mean_pp']:7.3f}     {r['sample_std_pp']:7.3f}       "
              f"{r['positive']}/{r['zero']}/{r['negative']}")
    print(f"TOTAL trajectories: {total}")


if __name__ == "__main__":
    main()
