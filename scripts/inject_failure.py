import sys
import os
import argparse
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.monitor import DatabaseProbe

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", type=str, required=True, choices=["latency", "cpu_stress", "memory_pressure", "db_crash"])
    parser.add_argument("--delay_ms", type=float, default=600)
    parser.add_argument("--duration", type=int, default=20)
    args = parser.parse_args()

    # Manual runtime adjustments hook directly into live SQLite probe parameters
    probe = DatabaseProbe()
    if args.type == "latency":
        print(f"Injecting standalone execution latency delay of {args.delay_ms}ms manually...")
        probe.inject_latency(args.delay_ms)
        import time
        time.sleep(args.duration)
        probe.clear_latency_injection()
        print("Latency sequence cleared.")

if __name__ == "__main__":
    main()