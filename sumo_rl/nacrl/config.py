# config.py
class NACRLConfig:
    # General
    DEVICE = "cuda"
    GAMMA = 0.99
    LAMBDA = 0.95
    MAX_GRAD_NORM = 0.5
    NR_OF_EPISODES = 50

    # Reward 
    PRESSURE_SCALE = 0.5
    QUEUE_SCALE = 0.2
    SWITCH_PENALTY = 0.05

    # Replay buffer
    BUFFER_SIZE = 120

    # Embedding
    EMBED_DIM = 128
    EMBED_HIDDEN_DIM = 512
    EMBED_LR = 2e-4

    # Actor
    ACTOR_HIDDEN_DIMS = [256, 256, 128]
    ACTOR_LR = 5e-4
    ENTROPY_COEF = 0.01

    # Critic
    CRITIC_HIDDEN_DIMS = [512, 256, 128]
    CRITIC_LR = 2.5e-4
    CRITIC_COEF = 1.0
    CRITIC_DELTA = 0.4   # Huber loss delta (SmoothL1)

    NEIGHBORS = {    
        "ts_0": ["ts_1", "ts_2"],
        "ts_1": ["ts_0"],
    }

    # Environment
    net_file="nets/3x3grid/3x3Grid2lanes.net.xml"
    route_file="nets/3x3grid/routes14000.rou.xml"
    delta_time=2
    yellow_time=2
    min_green=3
    max_green=80
    num_seconds=800
    out_csv=None

    # Plotter
    warmup_steps = 1
    smooth_window = 1
