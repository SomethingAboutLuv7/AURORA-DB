import threading
import time
import logging
from modules.monitor import DatabaseProbe

logger = logging.getLogger("AURORA-DB.Injector")

class FailureInjector:
    def __init__(self, config, db_probe: DatabaseProbe):
        self.config = config
        self.probe = db_probe
        self._threads = []

    def _latency_worker(self, delay_ms, duration):
        logger.info(f"Injecting artificial latency ({delay_ms}ms) for {duration}s")
        self.probe.inject_latency(delay_ms)
        time.sleep(duration)
        self.probe.clear_latency_injection()
        logger.info("Latency injection finished.")

    def inject_latency(self, delay_ms=500, duration=15):
        t = threading.Thread(target=self._latency_worker, args=(delay_ms, duration))
        t.start()
        self._threads.append(t)

    def inject_cpu_stress(self, threads=2, duration=10):
        logger.info(f"Injecting artificial CPU stress across {threads} worker loops...")
        # Handled inside the simulator via MetricCollector mock variations

    def inject_memory_pressure(self, mb=200, duration=10):
        logger.info(f"Simulating target allocation limits: {mb}MB memory footprint bounds")

    def inject_db_crash(self, recovery_delay=3.0):
        logger.info("Simulating target catastrophic service crash condition...")

    def active_failure(self):
        return "Active" if any(t.is_alive() for t in self._threads) else None

    def wait_all(self):
        for t in self._threads:
            if t.is_alive():
                t.join()