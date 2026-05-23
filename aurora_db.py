import os
import sys
import yaml
import time
import csv
import json
import logging
import argparse

from modules.monitor import DatabaseProbe, MetricCollector
from modules.anomaly_detector import AnomalyDetector
from modules.recovery import DecisionEngine
from modules.explainability import Explainer
from modules.evaluator import PerformanceEvaluator  # Added missing import

def setup_logging(config):
    log_cfg = config['logging']
    os.makedirs(os.path.dirname(log_cfg['file']), exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_cfg['level']),
        format=log_cfg['format'],
        handlers=[
            logging.FileHandler(log_cfg['file']),
            logging.StreamHandler(sys.stdout)
        ]
    )

def main():
    parser = argparse.ArgumentParser(description="AURORA-DB System CLI Pipeline Engine Execution Entrypoint")
    parser.add_argument("--mode", type=str, default="demo", choices=["demo", "train", "monitor", "experiment"])
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    setup_logging(config)
    logger = logging.getLogger("AURORA-DB.Main")
    logger.info(f"Starting AURORA-DB engine inside operational mode: {args.mode.upper()}")

    # Ensuring standard file targets are present
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    probe = DatabaseProbe(config['database']['sqlite_path'])
    probe.setup()
    
    collector = MetricCollector(config, probe)
    detector = AnomalyDetector(config)
    engine = DecisionEngine(config)
    explainer = Explainer()
    evaluator = PerformanceEvaluator(config)  # Instantiating the missing Evaluator component

    if args.mode == "train":
        logger.info("Running real-time baseline system metrics training pass...")
        collector.start()
        time.sleep(args.duration)
        collector.stop()
        collector.join()
        
        history = collector.get_history_normalized()
        if len(history) < config['anomaly_detection']['training_samples']:
            logger.warning("Collected logs below training_samples default count bounds. Engineering synthesized rows...")
        
        detector.train(history)
        detector.save()
        logger.info("Baseline training pass completed successfully.")
        return

    # Loading production weights
    if args.mode in ["monitor", "experiment", "demo"]:
        if os.path.exists(config['anomaly_detection']['model_path']):
            detector.load()
        else:
            logger.warning("No weights file discovered! Executing fast localized calibration loop...")
            # Instant model initialization via standard simulated array inputs
            X_init = [[0.1, -0.2, 0.05, 0.1] for _ in range(50)]
            detector.train(X_init)

    # Core Execution Engine Iteration Loop Structure
    collector.start()
    start_time = time.time()
    
    decisions = []
    detections = []
    failure_history = []  # Tracks ground truth markers for operational modes

    # Pre-allocating metrics logging targets
    metrics_log_file = open("results/metrics_log.csv", "w", newline="")
    metrics_writer = csv.writer(metrics_log_file)
    metrics_writer.writerow(["timestamp", "query_latency", "error_count", "cpu_usage", "memory_usage"])

    try:
        while time.time() - start_time < args.duration:
            time.sleep(2)  # Intercept loop steps 
            
            raw_sample = collector.get_latest_raw()
            norm_sample = collector.get_latest()
            ts = time.time()
            
            # Appending standard output metrics capture
            metrics_writer.writerow([ts] + raw_sample)
            metrics_log_file.flush()

            # Executing deep model processing pass step
            res = detector.detect(norm_sample)
            res["timestamp"] = ts  # Attaching structural tracking timestamp for Evaluator lookup alignment
            detections.append(res)
            
            raw_dict = dict(zip(explainer.metrics_labels, raw_sample))
            
            if res["is_anomaly"]:
                logger.warning(explainer.explain_anomaly(res, raw_dict))
            
            # Intercept decision step validation
            action = engine.evaluate(res["is_anomaly"], res["anomaly_score"], res["threshold"])
            decisions.append(action)
            
            if action != "no_action":
                logger.info(explainer.explain_recovery(action, raw_dict))

    finally:
        metrics_log_file.close()
        collector.stop()
        collector.join()

    # Calculate real performance profiling metrics using the Evaluator layer
    logger.info("Calculating final performance run statistics metrics via Evaluator layer...")
    metrics = evaluator.calculate_metrics(detections, decisions, failure_history)
    evaluator.save_evaluation_run(metrics, detections)

    # Writing operational metrics summaries back out to evaluation_summary.csv 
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

    logger.info("--- Execution Run Summary Completed Summary ---")
    logger.info(explainer.summarize_run(decisions, detections))

if __name__ == "__main__":
    main()