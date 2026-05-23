import time
import os
import json
import logging
import csv  # Explicitly declared at the top level

logger = logging.getLogger("AURORA-DB.Evaluator")

class PerformanceEvaluator:
    def __init__(self, config):
        self.config = config
        self.results_path = config['evaluation']['results_path']
        os.makedirs(self.results_path, exist_ok=True)

    def calculate_metrics(self, detections, decisions, failure_history) -> dict:
        total_windows = len(detections)
        if total_windows == 0:
            return {
                "detection_accuracy": 0.0,
                "false_alarm_rate": 0.0,
                "mean_detection_time_seconds": 0.0,
                "recovery_success_rate": 0.0
            }

        tp, fp, tn, fn = 0, 0, 0, 0
        detection_times = []
        
        for det in detections:
            is_anomaly = det["is_anomaly"]
            timestamp = det.get("timestamp", time.time())
            
            was_injected = False
            injection_start = None
            for fail in failure_history:
                start = fail["start_time"]
                end = start + fail["duration_seconds"]
                if start <= timestamp <= end:
                    was_injected = True
                    injection_start = start
                    break

            if was_injected:
                if is_anomaly:
                    tp += 1
                    if injection_start is not None:
                        detection_times.append(max(0.0, timestamp - injection_start))
                else:
                    fn += 1
            else:
                if is_anomaly:
                    fp += 1
                else:
                    tn += 1

        accuracy = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        mean_detection_time = sum(detection_times) / len(detection_times) if detection_times else 0.0

        # Safely reading the action log file line by line
        recovery_log_path = self.config['recovery']['log_path']
        total_actions = 0
        successful_actions = 0
        
        if os.path.exists(recovery_log_path):
            with open(recovery_log_path, "r") as f:
                for line in f:
                    try:
                        log_entry = json.loads(line.strip())
                        if log_entry.get("action_executed") != "no_action":
                            total_actions += 1
                            if log_entry.get("success", False):
                                successful_actions += 1
                    except Exception:
                        continue

        recovery_success_rate = successful_actions / total_actions if total_actions > 0 else 1.0

        return {
            "detection_accuracy": accuracy,
            "false_alarm_rate": false_alarm_rate,
            "mean_detection_time_seconds": mean_detection_time,
            "recovery_success_rate": recovery_success_rate
        }

    def save_evaluation_run(self, metrics, raw_detections):
        import json
        from datetime import datetime

        os.makedirs(self.results_path, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = os.path.join(self.results_path, f"evaluation_{timestamp}.json")

        cleaned_detections = []
        for det in raw_detections:
            cleaned_det = {}
            for key, val in det.items():
                if hasattr(val, 'item'):
                    cleaned_det[key] = val.item()
                else:
                    cleaned_det[key] = val
            cleaned_detections.append(cleaned_det)

        cleaned_metrics = {k: (v.item() if hasattr(v, 'item') else v) for k, v in metrics.items()}

        with open(report_file, "w") as f:
            json.dump({"metrics": cleaned_metrics, "detections": cleaned_detections}, f, indent=4)