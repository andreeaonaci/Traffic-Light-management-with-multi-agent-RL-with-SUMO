# main.py
import os
import torch
import datetime

from sumo_rl.environment.sumo_env import SumoEnv
from sumo_rl.nacrl.trainer import NACRLTrainer
from sumo_rl.nacrl.config import NACRLConfig
from plotter import PaperPlotter


def main():
    cfg = NACRLConfig()
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"[MAIN] Using device: {device}")

    env = SumoEnv(
        net_file=cfg.net_file,
        route_file=cfg.route_file,
        delta_time=cfg.delta_time,
        yellow_time=cfg.yellow_time,
        min_green=cfg.min_green,
        max_green=cfg.max_green,
        num_seconds=cfg.num_seconds,
        out_csv=cfg.out_csv,
        cfg=cfg,
    )

    states = env.reset()
    obs_dim = next(iter(states.values())).shape[0]
    action_dim = env.traffic_signals[next(iter(env.ts_ids))].num_green_phases
    num_agents = len(env.ts_ids)

    trainer = NACRLTrainer(
        config=cfg,
        obs_dim=obs_dim,
        action_dim=action_dim,
        num_agents=num_agents,
        device=device,
    )

    num_episodes = cfg.NR_OF_EPISODES
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_root = os.path.join("outputs", timestamp)
    os.makedirs(output_root, exist_ok=True)

    for ep in range(num_episodes):
        print(f"\n[EPISODE {ep}] Starting")
        done = False
        states = env.reset()

        ep_dir = os.path.join(output_root, f"episode_{ep:04d}")
        env.out_csv = os.path.join(ep_dir, "metrics.csv")
        os.makedirs(ep_dir, exist_ok=True)

        while not done:
            torch_states = {
                k: v.to(device, dtype=torch.float32)
                for k, v in states.items()
            }

            actions, _ = trainer.act(torch_states)
            next_states, rewards, done, _ = env.step(actions)

            for aid in states.keys():
                trainer.store(
                    aid,
                    torch_states[aid],
                    torch.tensor(actions[aid], device=device),
                    rewards[aid].detach(),                          # already tensor
                    next_states[aid].detach(), 
                    done,
                )

            states = next_states

        env.save_csv()
        losses = trainer.update()
        print(f"[EPISODE {ep}] Losses: {losses}")

    env.close()

    print("[MAIN] Training finished, generating plots")
    plotter = PaperPlotter(
        csv_dir=output_root,
        out_dir=os.path.join(output_root, "paper_plots"),
        warmup_steps=cfg.warmup_steps,
        smooth_window=cfg.smooth_window,
    )
    plotter.plot()


if __name__ == "__main__":
    main()
