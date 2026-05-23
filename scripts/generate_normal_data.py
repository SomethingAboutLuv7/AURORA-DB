import os
import csv
import random
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/normal_data.csv")
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Generated distribution as documented in Section 6.1
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_latency", "error_count", "cpu_usage", "memory_usage"])
        
        for _ in range(args.samples):
            latency = max(0.0, random.normalvariate(10, 2))
            errors = max(0.0, random.normalvariate(0.1, 0.1))
            cpu = max(0.0, random.normalvariate(20, 3))
            memory = max(0.0, random.normalvariate(40, 3))
            writer.writerow([latency, errors, cpu, memory])

if __name__ == "__main__":
    main()