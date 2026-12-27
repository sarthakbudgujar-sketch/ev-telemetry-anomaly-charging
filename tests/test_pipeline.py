import unittest
from pathlib import Path

from src.pipeline import cluster_charging_behavior, detect_anomalies, generate_stream_and_charging, run_pipeline


class TestEvAnomalyChargingPipeline(unittest.TestCase):
    def test_anomaly_detection_beats_baseline_and_catches_faults(self):
        stream, _ = generate_stream_and_charging(n_ticks=3000, n_vehicles=30)
        scored, metrics = detect_anomalies(stream)
        self.assertEqual(len(scored), 3000)
        self.assertGreater(metrics["isolation_forest"]["f1"], 0.70)
        self.assertGreater(metrics["zscore"]["f1"], 0.70)

    def test_charging_clusters_find_3_profiles(self):
        _, charge = generate_stream_and_charging(n_ticks=600, n_vehicles=20)
        _, metrics = cluster_charging_behavior(charge)
        self.assertEqual(metrics["optimal_k"], 3)
        self.assertGreater(metrics["best_silhouette"], 0.55)

    def test_end_to_end_pipeline(self):
        report = run_pipeline(Path(__file__).resolve().parent.parent)
        self.assertEqual(report["anomaly_detection"]["total_readings"], 12000)
        self.assertEqual(report["charging_clustering"]["sessions"], 900)


if __name__ == "__main__":
    unittest.main()
