# plotter.py
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class PaperPlotter:
    def __init__(
        self,
        csv_dir,
        out_dir="plots",
        warmup_steps=100,
        smooth_window=10,
        episode_duration=3600,
    ):
        self.csv_dir = csv_dir
        self.out_dir = out_dir
        self.warmup_steps = warmup_steps
        self.smooth_window = smooth_window
        self.episode_duration = episode_duration

        os.makedirs(self.out_dir, exist_ok=True)

    @staticmethod
    def _moving_average(x, w):
        if len(x) < w:
            return np.array(x)
        return np.convolve(x, np.ones(w) / w, mode="valid")

    # ------------------------------------------------------------
    # Load episodes (episode_xxxx/*.csv)
    # ------------------------------------------------------------
    def load_episodes(self):
        episode_dirs = sorted(
            d for d in glob.glob(os.path.join(self.csv_dir, "episode_*"))
            if os.path.isdir(d)
        )

        episodes = []

        for d in episode_dirs:
            csvs = glob.glob(os.path.join(d, "*.csv"))
            if not csvs:
                continue

            df = pd.read_csv(csvs[0])

            df = df[df["system_total_running"] > 0]
            if self.warmup_steps > 0:
                df = df.iloc[self.warmup_steps:]

            if len(df) > 0:
                episodes.append(df)

        print(f"[PLOT] Loaded {len(episodes)} episodes")
        return episodes

    # ------------------------------------------------------------
    # Metrics aligned with NACRL paper
    # ------------------------------------------------------------
    def compute_metrics(self, episodes):
        mean_wait = []
        mean_speed = []
        throughput = []
        mean_pressure = []
        mean_queue = []
        phase_switches = []

        for df in episodes:
            mean_wait.append(df["system_mean_waiting_time"].mean())
            mean_speed.append(df["system_mean_speed"].mean())

            throughput.append(
                df["system_total_departed"].iloc[-1] / self.episode_duration
            )

            # avg_queue.append(df["system_total_stopped"].mean())

            mean_pressure.append(df["system_total_pressure"].mean())

            # mean_queue.append(
            #     (df["system_total_in_queue"] / df["system_total_running"]).mean()
            # )
            mean_queue.append(df["system_total_stopped"].mean())


            phase_switches.append(df["system_phase_switches"].sum())

        return {
            "mean_wait": mean_wait,
            "mean_speed": mean_speed,
            "throughput": throughput,
            "mean_pressure": mean_pressure,
            "mean_queue": mean_queue,
            "phase_switches": phase_switches,
        }

    # ------------------------------------------------------------
    # Plot all paper figures
    # ------------------------------------------------------------
    def plot(self):
        episodes = self.load_episodes()
        metrics = self.compute_metrics(episodes)

        for k in metrics:
            metrics[k] = self._moving_average(
                metrics[k], self.smooth_window
            )

        x = np.arange(len(metrics["mean_wait"]))

        self._plot(
            x,
            metrics["mean_wait"],
            "Episode",
            "Mean Waiting Time (s)",
            "Average Waiting Time",
            "avg_waiting_time.png",
        )

        self._plot(
            x,
            metrics["mean_queue"],
            "Episode",
            "Average Queue Length",
            "Queue Length",
            "queue_length.png",
        )

        self._plot(
            x,
            metrics["throughput"],
            "Episode",
            "Vehicles / second",
            "Throughput",
            "throughput.png",
        )

        self._plot(
            x,
            metrics["mean_speed"],
            "Episode",
            "Mean Speed (m/s)",
            "Mean Speed",
            "mean_speed.png",
        )

        self._plot(
            x,
            metrics["mean_pressure"],
            "Episode",
            "Intersection Pressure",
            "Network Pressure",
            "pressure.png",
        )

        self._plot(
            x,
            metrics["phase_switches"],
            "Episode",
            "Number of Switches",
            "Phase Switching Frequency",
            "phase_switches.png",
        )

        print(f"[PLOT] Plots saved to {os.path.abspath(self.out_dir)}")

    def _plot(self, x, y, xlabel, ylabel, title, filename):
        plt.figure()
        plt.plot(x, y)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, filename))
        plt.close()


if __name__ == "__main__":
    csv_dir = "outputs/20260203-140953"
    plotter = PaperPlotter(
        csv_dir=csv_dir,
        out_dir=os.path.join(csv_dir, "paper_plots"),
        warmup_steps=100,
        smooth_window=5,
    )
    plotter.plot()
