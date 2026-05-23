import sys
import os
import time
import yaml
import logging
import csv  # Explicitly declared here as well

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.monitor import DatabaseProbe, MetricCollector
from modules.anomaly_detector import AnomalyDetector
from modules.recovery import DecisionEngine
from modules.evaluator import PerformanceEvaluator
from modules.explainability import Explainer

def main():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    logger = logging.getLogger("AURORA-DB.ExperimentRunner")
    logger.info("Initializing automated lifecycle experiment run...")

    probe = DatabaseProbe(config['database']['sqlite_path'])
    probe.setup()
    
    collector = MetricCollector(config, probe)
    detector = AnomalyDetector(config)
    engine = DecisionEngine(config)
    evaluator = PerformanceEvaluator(config)
    explainer = Explainer()

    if os.path.exists(config['anomaly_detection']['model_path']):
        detector.load()
    else:
        logger.warning("No pre-trained parameters found! Initializing quick calibration...")
        X_init = [[0.05, -0.1, 0.02, 0.05] for _ in range(50)]
        detector.train(X_init)

    detections = []
    decisions = []
    failure_history = []

    os.makedirs("results", exist_ok=True)
    metrics_log_file = open("results/metrics_log.csv", "w", newline="")
    metrics_writer = csv.writer(metrics_log_file)
    metrics_writer.writerow(["timestamp", "query_latency", "error_count", "cpu_usage", "memory_usage"])

    duration = 60
    start_time = time.time()
    failure_triggered = False

    collector.start()
    try:
        while True:
            current_elapsed = time.time() - start_time
            if current_elapsed >= duration:
                break

            if 15 <= current_elapsed < 35 and not failure_triggered:
                logger.warning(">>> TIMELINE TRIGGER: Injecting 600ms latency profile disruption...")
                probe.inject_latency(delay_ms=600)
                failure_history.append({
                    "type": "latency",
                    "start_time": time.time(),
                    "duration_seconds": 20
                })
                failure_triggered = True

            if current_elapsed >= 35 and failure_triggered and probe._latency_injection > 0:
                logger.info(">>> TIMELINE TRIGGER: Stopping runtime failure injection window...")
                probe.clear_latency_injection()

            time.sleep(2)
            
            raw_sample = collector.get_latest_raw()
            norm_sample = collector.get_latest()
            ts = time.time()

            metrics_writer.writerow([ts] + raw_sample)
            metrics_log_file.flush()

            res = detector.detect(norm_sample)
            res["timestamp"] = ts  
            detections.append(res)
            
            raw_dict = dict(zip(explainer.metrics_labels, raw_sample))

            if res["is_anomaly"]:
                logger.warning(explainer.explain_anomaly(res, raw_dict))

            action = engine.evaluate(res["is_anomaly"], res["anomaly_score"], res["threshold"])
            decisions.append(action)

            if action != "no_action":
                logger.info(explainer.explain_recovery(action, raw_dict))

    finally:
        metrics_log_file.close()
        collector.stop()
        collector.join()

    logger.info("Parsing dataset matrix values inside evaluation suite modules...")
    metrics = evaluator.calculate_metrics(detections, decisions, failure_history)
    evaluator.save_evaluation_run(metrics, detections)

    summary_path = os.path.join(config['evaluation']['results_path'], "evaluation_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Accuracy", "False_Alarm_Rate", "Mean_Detection_Time_Sec", "Recovery_Success_Rate"])
        writer.writerow([
            f"{metrics['detection_accuracy'] * 100:.2f}%",
            f"{metrics['false_alarm_rate'] * 100:.2f}%",
            f"{metrics['mean_detection_time_seconds']:.2f}s",
            f"{metrics['recovery_success_rate'] * 100:.2f}%"
        ])

    print("\n" + "="*50)
    print("        AURORA-DB EXPERIMENT SUITE RESULTS        ")
    print("="*50)
    print(f" Detection Accuracy   : {metrics['detection_accuracy'] * 100:.1f}%")
    print(f" False Alarm Rate      : {metrics['false_alarm_rate'] * 100:.1f}%")
    print(f" Mean Detection Time   : {metrics['mean_detection_time_seconds']:.2f} seconds")
    print(f" Recovery Success Rate : {metrics['recovery_success_rate'] * 100:.1f}%")
    print("="*50)

if __name__ == "__main__":
    main()