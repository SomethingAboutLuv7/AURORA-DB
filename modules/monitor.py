import time
import sqlite3
import random
import logging
import threading
from collections import deque

logger = logging.getLogger("AURORA-DB.Monitor")

class DatabaseProbe:
    def __init__(self, db_path="data/aurora_demo.db"):
        self.db_path = db_path
        self._latency_injection = 0.0
        self._error_counter = 0

    def setup(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS probe_metric (id INTEGER PRIMARY KEY, ts REAL)")
            conn.commit()

    def measure_latency(self) -> float:
        # Simulated baseline latency ~10ms + injected delay
        start = time.time()
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("SELECT 1").fetchone()
            time.sleep(random.normalvariate(0.010, 0.002))
        except Exception:
            self._error_counter += 1
            
        if self._latency_injection > 0:
            time.sleep(self._latency_injection / 1000.0)
            
        return (time.time() - start) * 1000.0

    def get_and_reset_errors(self) -> int:
        errors = self._error_counter
        self._error_counter = 0
        return errors

    def inject_latency(self, delay_ms=500):
        self._latency_injection = delay_ms

    def clear_latency_injection(self):
        self._latency_injection = 0.0


class MetricCollector(threading.Thread):
    def __init__(self, config, probe: DatabaseProbe, interval_seconds=2):
        super().__init__()
        self.config = config
        self.probe = probe
        self.interval_seconds = interval_seconds
        self.running = False
        self.history = deque(maxlen=1000)
        
        # Hardcoded normalisation expectations from documentation formula limits
        self.mu = [10.0, 0.1, 20.0, 40.0]
        self.sigma = [2.0, 0.1, 3.0, 3.0]
        self.epsilon = 10**-6

    def run(self):
        self.running = True
        while self.running:
            latency = self.probe.measure_latency()
            errors = self.probe.get_and_reset_errors()
            
            # Simulated environment fallbacks for missing OS infrastructure
            cpu = max(0.0, random.normalvariate(20.0, 3.0))
            mem = max(0.0, random.normalvariate(40.0, 3.0))
            
            raw_metrics = [latency, float(errors), cpu, mem]
            norm_metrics = [
                (raw_metrics[i] - self.mu[i]) / (self.sigma[i] + self.epsilon)
                for i in range(4)
            ]
            
            self.history.append((raw_metrics, norm_metrics))
            time.sleep(self.interval_seconds)

    def stop(self):
        self.running = False

    def get_latest(self):
        return self.history[-1][1] if self.history else [0.0, 0.0, 0.0, 0.0]

    def get_latest_raw(self):
        return self.history[-1][0] if self.history else [0.0, 0.0, 0.0, 0.0]

    def get_history_normalized(self):
        return [item[1] for item in self.history]