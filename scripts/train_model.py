import sys
import os
import csv
import yaml
import numpy as np

# Adjust pythonpath to ensure modules resolve gracefully
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.anomaly_detector import AnomalyDetector

def main():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    data_path = "data/normal_data.csv"
    X = []
    
    with open(data_path, "r") as f:
        reader = csv.reader(f)
        next(reader)  # Header skip
        for row in reader:
            # Re-mapping configuration values
            mu = [10.0, 0.1, 20.0, 40.0]
            sigma = [2.0, 0.1, 3.0, 3.0]
            eps = 10**-6
            norm_row = [(float(row[i]) - mu[i]) / (sigma[i] + eps) for i in range(4)]
            X.append(norm_row)

    detector = AnomalyDetector(config)
    print("Training model across structured baseline matrix parameters...")
    detector.train(X, epochs=100)
    detector.save()
    print(f"Model saved completely out to target destination path: {config['anomaly_detection']['model_path']}")

if __name__ == "__main__":
    main()