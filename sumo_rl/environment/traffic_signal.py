import os
import sys
import torch

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    raise ImportError("Please declare the environment variable 'SUMO_HOME'")


class TrafficSignal:
    """
    Traffic signal abstraction with full pressure support (incoming / outgoing lanes),
    aligned with NACRL paper.
    """

    MIN_GAP = 2.5

    def __init__(
        self,
        env,
        ts_id: str,
        delta_time: int,
        yellow_time: int,
        min_green: int,
        max_green: int,
        enforce_max_green: bool,
        begin_time: int,
        conn,
        device: str = "cpu",
    ):
        self.env = env
        self.id = ts_id
        self.sumo = conn
        self.device = torch.device(device)

        self.delta_time = delta_time
        self.yellow_time = yellow_time
        self.min_green = min_green
        self.max_green = max_green
        self.enforce_max_green = enforce_max_green

        self.green_phase = 0
        self.is_yellow = False
        self.time_since_last_phase_change = 0
        self.next_action_time = begin_time

        self._build_phases()
        self._build_lanes()

    # ------------------------------------------------------------------
    # Phase logic
    # ------------------------------------------------------------------
    def _build_phases(self):
        logic = self.sumo.trafficlight.getAllProgramLogics(self.id)[0]
        phases = logic.phases

        self.green_phases = []
        self.yellow_map = {}

        for phase in phases:
            if "y" not in phase.state:
                self.green_phases.append(phase)

        self.num_green_phases = len(self.green_phases)
        self.all_phases = list(self.green_phases)

        for i, p1 in enumerate(self.green_phases):
            for j, p2 in enumerate(self.green_phases):
                if i == j:
                    continue
                yellow_state = ""
                for k in range(len(p1.state)):
                    if p1.state[k] in "Gg" and p2.state[k] in "rs":
                        yellow_state += "y"
                    else:
                        yellow_state += p1.state[k]
                self.yellow_map[(i, j)] = len(self.all_phases)
                self.all_phases.append(
                    self.sumo.trafficlight.Phase(self.yellow_time, yellow_state)
                )

        logic.phases = self.all_phases
        self.sumo.trafficlight.setProgramLogic(self.id, logic)
        self.sumo.trafficlight.setRedYellowGreenState(
            self.id, self.all_phases[0].state
        )

    # ------------------------------------------------------------------
    # Lane topology (CRITICAL FOR PRESSURE)
    # ------------------------------------------------------------------
    def _build_lanes(self):
        # Incoming lanes (controlled lanes)
        self.in_lanes = list(
            dict.fromkeys(self.sumo.trafficlight.getControlledLanes(self.id))
        )

        # Outgoing lanes via connections
        self.out_lanes = set()
        for lane in self.in_lanes:
            links = self.sumo.lane.getLinks(lane)
            for link in links:
                out_lane = link[0]
                self.out_lanes.add(out_lane)

        self.out_lanes = list(self.out_lanes)

        self.num_in_lanes = len(self.in_lanes)
        self.num_out_lanes = len(self.out_lanes)

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------
    def set_next_phase(self, action):
        if isinstance(action, torch.Tensor):
            action = int(action.item())

        if self.enforce_max_green and \
           action == self.green_phase and \
           self.time_since_last_phase_change >= self.max_green:
            action = (self.green_phase + 1) % self.num_green_phases

        if action == self.green_phase or \
           self.time_since_last_phase_change < self.min_green:
            self.sumo.trafficlight.setRedYellowGreenState(
                self.id, self.all_phases[self.green_phase].state
            )
        else:
            yellow_idx = self.yellow_map[(self.green_phase, action)]
            self.sumo.trafficlight.setRedYellowGreenState(
                self.id, self.all_phases[yellow_idx].state
            )
            self.green_phase = action
            self.is_yellow = True
            self.time_since_last_phase_change = 0

        self.next_action_time = self.env.sim_step + self.delta_time

    def update(self):
        self.time_since_last_phase_change += 1
        if self.is_yellow and self.time_since_last_phase_change >= self.yellow_time:
            self.sumo.trafficlight.setRedYellowGreenState(
                self.id, self.all_phases[self.green_phase].state
            )
            self.is_yellow = False

    # ------------------------------------------------------------------
    # Measurements (torch)
    # ------------------------------------------------------------------
    def get_queue_per_lane(self):
        return torch.tensor(
            [
                self.sumo.lane.getLastStepHaltingNumber(l)
                for l in self.in_lanes
            ],
            dtype=torch.float32,
            device=self.device,
        )

    def get_out_queue_per_lane(self):
        return torch.tensor(
            [
                self.sumo.lane.getLastStepHaltingNumber(l)
                for l in self.out_lanes
            ],
            dtype=torch.float32,
            device=self.device,
        )

    def get_pressure(self):
        """
        Max-pressure signal:
        sum(in_queues) - sum(out_queues)
        """
        in_q = self.get_queue_per_lane().sum()
        out_q = self.get_out_queue_per_lane().sum()
        return in_q - out_q

    def get_log_pressure(self):
        pressure = self.get_pressure()
        return torch.sign(pressure) * torch.log1p(torch.abs(pressure))

    def get_waiting_time_per_lane(self):
        waits = []
        for lane in self.in_lanes:
            vehs = self.sumo.lane.getLastStepVehicleIDs(lane)
            waits.append(sum(self.sumo.vehicle.getWaitingTime(v) for v in vehs))

        return torch.tensor(
            waits,
            dtype=torch.float32,
            device=self.device,
        )

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def get_state(self):
        """
        State:
        [phase, in_queues, out_queues]
        """
        phase = torch.tensor(
            [self.green_phase],
            dtype=torch.float32,
            device=self.device,
        )

        in_q = self.get_queue_per_lane()
        out_q = self.get_out_queue_per_lane()

        return torch.cat([phase, in_q, out_q], dim=0)
