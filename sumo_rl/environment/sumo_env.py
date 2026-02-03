import math
import os
import queue
import sys
from pathlib import Path
import torch
import pandas as pd


if "SUMO_HOME" not in os.environ:
    raise RuntimeError("SUMO_HOME is not set")

tools = os.path.join(os.environ["SUMO_HOME"], "tools")
sys.path.append(tools)
import sumolib
import traci

from .traffic_signal import TrafficSignal


class SumoEnv:
    """
    Minimal SUMO environment aligned with:
    'Multi-Objective Traffic Signal Control Using Network-Wide Agent Coordinated RL'
    """

    def __init__(
        self,
        net_file,
        route_file,
        delta_time=5,
        yellow_time=2,
        min_green=5,
        max_green=50,
        begin_time=0,
        num_seconds=3600,
        sumo_seed="random",
        use_gui=False,
        out_csv=None,
        safety_penalty=1.0,
        wait_weight=1.0,
        device="cpu",
        cfg=None,
    ):
        self.net_file = net_file
        self.route_file = route_file

        self.delta_time = delta_time
        self.yellow_time = yellow_time
        self.min_green = min_green
        self.max_green = max_green
        self.begin_time = begin_time
        self.sim_end = begin_time + num_seconds

        self.sumo_seed = sumo_seed
        self.use_gui = use_gui

        self.safety_penalty = safety_penalty
        self.wait_weight = wait_weight

        self.device = torch.device(device)

        self.out_csv = out_csv
        self.metrics = []

        self.total_departed = 0

        self.sumo = None
        self.traffic_signals = {}
        self.ts_ids = []
        self.last_actions = {}
        self.sim_step = 0
        self.cfg = cfg

    # ------------------------------------------------------------------
    # SUMO lifecycle
    # ------------------------------------------------------------------
    def reset(self):
        if self.sumo is not None:
            self.close()

        self._start_sumo()
        self._build_traffic_signals()

        self.metrics = []
        self.last_actions = {ts: [] for ts in self.ts_ids}

        return self.get_states()

    def close(self):
        if self.sumo is not None:
            traci.close()
            self.sumo = None

    def _start_sumo(self):
        binary = sumolib.checkBinary("sumo-gui" if self.use_gui else "sumo")
        cmd = [
            binary,
            "-n", self.net_file,
            "-r", self.route_file,
        ]

        if self.sumo_seed == "random":
            cmd.append("--random")
        else:
            cmd.extend(["--seed", str(self.sumo_seed)])

        traci.start(cmd)
        self.sumo = traci
        self.ts_ids = list(self.sumo.trafficlight.getIDList())

    def _build_traffic_signals(self):
        self.traffic_signals = {
            ts: TrafficSignal(
                env=self,
                ts_id=ts,
                delta_time=self.delta_time,
                yellow_time=self.yellow_time,
                min_green=self.min_green,
                max_green=self.max_green,
                enforce_max_green=False,
                begin_time=self.begin_time,
                conn=self.sumo,
                device=self.device,
            )
            for ts in self.ts_ids
        }

    # ------------------------------------------------------------------
    # Environment interaction
    # ------------------------------------------------------------------
    def step(self, actions):
        """
        actions: dict {ts_id: int or 0-dim torch tensor}
        """
        for ts, a in actions.items():
            self.traffic_signals[ts].set_next_phase(a)

            a_int = int(a.item()) if isinstance(a, torch.Tensor) else int(a)
            self.last_actions[ts].append(a_int)
            if len(self.last_actions[ts]) > 3:
                self.last_actions[ts].pop(0)

        for _ in range(self.delta_time):
            self._sumo_step()

        states = self.get_states()
        rewards = self.compute_rewards()
        done = self.sumo.simulation.getTime() >= self.sim_end
        info = self.collect_metrics()
        self.sim_step += 1

        return states, rewards, done, info

    def _sumo_step(self):
        self.sumo.simulationStep()
        for ts in self.traffic_signals.values():
            ts.update()

    # ------------------------------------------------------------------
    # State / Reward (TORCH)
    # ------------------------------------------------------------------
    def get_states(self):
        return {
            ts: self.traffic_signals[ts].get_state()
            for ts in self.ts_ids
        }

    def compute_rewards(self):
        rewards = {}

        for ts_id, signal in self.traffic_signals.items():

            in_q = torch.zeros(1, device=self.device)
            out_q = torch.zeros(1, device=self.device)

            for lane in signal.in_lanes:
                in_q += self.sumo.lane.getLastStepHaltingNumber(lane)

            for lane in signal.out_lanes:
                out_q += self.sumo.lane.getLastStepHaltingNumber(lane)

            # --- PRESSURE (paper definition) ---
            pressure = torch.abs(in_q - out_q)

            # --- LOG-SCALED PRESSURE ---
            pressure_term = -torch.log1p(pressure)

            # --- PHASE SWITCH PENALTY ---
            switch_penalty = torch.tensor(0.0, device=self.device)
            actions = self.last_actions[ts_id]
            if len(actions) == 3 and not (actions[0] == actions[1] == actions[2]):
                switch_penalty = self.safety_penalty

            # --- FINAL REWARD ---
            reward = (
                    - self.cfg.PRESSURE_SCALE * torch.log1p(pressure)
                    - self.cfg.QUEUE_SCALE * torch.log1p(out_q)
                    - self.cfg.SWITCH_PENALTY * switch_penalty
                )
            # reward = pressure_term - switch_penalty

            rewards[ts_id] = reward.squeeze()

        return rewards



    # ------------------------------------------------------------------
    # Metrics (offline logging only)
    # ------------------------------------------------------------------
    def collect_metrics(self):
        # ===============================
        # VEHICLE-LEVEL METRICS
        # ===============================
        vehicles = self.sumo.vehicle.getIDList()

        speeds = [self.sumo.vehicle.getSpeed(v) for v in vehicles]
        waits = [self.sumo.vehicle.getWaitingTime(v) for v in vehicles]

        # ===============================
        # INTERSECTION-LEVEL METRICS
        # ===============================
        total_in_queue = 0
        total_out_queue = 0
        total_pressure = 0
        total_switches = 0

        for ts_id, signal in self.traffic_signals.items():
            in_q = 0
            out_q = 0

            for lane in signal.in_lanes:
                in_q += self.sumo.lane.getLastStepHaltingNumber(lane)

            for lane in signal.out_lanes:
                out_q += self.sumo.lane.getLastStepHaltingNumber(lane)

            pressure = abs(in_q - out_q)
            pressure = -math.log(1+pressure)  # <===> torch.log1p

            total_in_queue += in_q
            total_out_queue += out_q
            total_pressure += pressure

            actions = self.last_actions.get(ts_id, [])
            if len(actions) == 3 and not (actions[0] == actions[1] == actions[2]):
                total_switches += 1

        # ===============================
        # SYSTEM METRICS (PAPER-ALIGNED)
        # ===============================
        # self.total_departed += self.sumo.simulation.getDepartedNumber()
        system_total_departed = self.sumo.simulation.getDepartedNumber()
        simulation_time = self.sumo.simulation.getTime() if self.sumo.simulation.getTime() > 0 else 1.0
        throughput = system_total_departed / simulation_time
        info = {
            # time
            "time": self.sumo.simulation.getTime(),

            # traffic flow
            "system_total_running": len(vehicles),
            "system_total_departed": throughput,

            # queue length
            "system_total_stopped": total_in_queue,

            # delay
            "system_total_waiting_time": sum(waits),
            "system_mean_waiting_time": (
                sum(waits) / len(waits) if waits else 0.0
            ),

            # efficiency
            "system_mean_speed": (
                sum(speeds) / len(speeds) if speeds else 0.0
            ),

            # congestion
            "system_total_in_queue": total_in_queue,
            "system_total_out_queue": total_out_queue,

            # pressure (paper core metric)
            "system_total_pressure": total_pressure,

            # safety / stability
            "system_phase_switches": total_switches,
        }

        self.metrics.append(info)
        return info


    def save_csv(self):
        if self.out_csv is None:
            return

        df = pd.DataFrame(self.metrics)
        Path(self.out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.out_csv, index=False)
