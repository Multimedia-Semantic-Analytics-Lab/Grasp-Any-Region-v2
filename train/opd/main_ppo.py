"""Keep Ray machine adaptations separate from training and its loss function."""
import os


def main():
    if os.environ.get("VERL_DISABLE_RAY_RUNTIME_ENV") == "1":
        import ray
        if not ray.is_initialized():
            ray.init(include_dashboard=False, num_gpus=int(os.environ["VERL_LAUNCHER_NUM_GPUS"]))
    from verl.trainer.main_ppo import main as verl_main
    verl_main()


if __name__ == "__main__":
    main()
