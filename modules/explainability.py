import numpy as np

class Explainer:
    def __init__(self, top_k=2):
        self.top_k = top_k
        self.metrics_labels = ["query_latency", "error_count", "cpu_usage", "memory_usage"]

    def explain_anomaly(self, result, raw_dict):
        feat_errors = result["feature_errors"]
        top_indices = np.argsort(feat_errors)[::-1][:self.top_k]
        
        reasons = [self.metrics_labels[i] for i in top_indices]
        return f"Anomaly detected! Primary driver metrics: {', '.join(reasons)}."

    def explain_recovery(self, action, raw_dict):
        if action == "no_action":
            return "System monitored standard fluctuations. No structural adjustments required."
        return f"Mitigation engine ran self-healing sequence via [{action}]."

    def summarize_run(self, decisions, detections):
        return f"Session complete. Checked {len(detections)} points. Triggered actions: {set(decisions)}"