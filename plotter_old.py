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
        num_intersections=1,
    ):
        self.csv_dir = csv_dir
        self.out_dir = out_dir
        self.warmup_steps = warmup_steps
        self.smooth_window = smooth_window
        self.episode_duration = episode_duration
        self.num_intersections = num_intersections

        os.makedirs(self.out_dir, exist_ok=True)

    @staticmethod
    def _moving_average(x, w):
        if len(x) < w:
            return np.array(x)
        return np.convolve(x, np.ones(w) / w, mode="valid")

    def load_episodes(self):
        episode_dirs = sorted(
            d for d in glob.glob(os.path.join(self.csv_dir, "episode_*"))
            if os.path.isdir(d)
        )

        episodes = []

        for d in episode_dirs:
            csv_files = glob.glob(os.path.join(d, "*.csv"))
            if not csv_files:
                continue

            df = pd.read_csv(csv_files[0])

            # remove empty steps
            df = df[df["system_total_running"] > 0]

            # remove warmup
            if self.warmup_steps > 0:
                df = df.iloc[self.warmup_steps:]

            if len(df) > 0:
                episodes.append(df)

        print(f"[PLOT] Loaded {len(episodes)} episodes")
        return episodes


    def compute_metrics(self, episodes):
        avg_wait = []
        avg_queue = []
        throughput = []
        avg_speed = []

        for df in episodes:
            avg_wait.append(df["system_mean_waiting_time"].mean())
            avg_queue.append(
                (df["system_total_waiting_time"] / df["system_total_running"]).mean()
            )
            avg_speed.append(df["system_mean_speed"].mean())
            throughput.append(df["system_total_departed"].iloc[-1] / self.episode_duration)
    
        return avg_wait, avg_queue, throughput, avg_speed

    def plot(self):
        episodes = self.load_episodes()
        avg_wait, avg_queue, throughput, avg_speed = self.compute_metrics(episodes)

        avg_wait = self._moving_average(avg_wait, self.smooth_window)
        avg_queue = self._moving_average(avg_queue, self.smooth_window)
        throughput = self._moving_average(throughput, self.smooth_window)
        avg_speed = self._moving_average(avg_speed, self.smooth_window)

        x = np.arange(len(avg_wait))

        self._plot(x, avg_wait, "Episode", "Mean Waiting Time (s)",
                   "Average Waiting Time", "avg_waiting_time.png")

        self._plot(x, avg_queue, "Episode", "Avg Queue Length",
                   "Queue Length", "queue_length.png")

        self._plot(x, throughput, "Episode", "Vehicles / second",
                   "Throughput", "throughput.png")

        self._plot(x, avg_speed, "Episode", "Mean Speed (m/s)",
                   "Mean Speed", "mean_speed.png")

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


# End of plotter.py
if __name__ == "__main__":
    plotter = PaperPlotter(
        csv_dir="outputs/20260202-173352",
        out_dir="paper_plots_old",
        warmup_steps=1,
        smooth_window=1,
    )
    plotter.plot()