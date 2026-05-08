try:
    # until python 3.10
    from collections import Mapping
except:
    # from python 3.10
    from collections.abc import Mapping
from copy import deepcopy
import os, time, datetime, pprint, threading, shutil
from types import SimpleNamespace as SN

from os.path import dirname, abspath
import sys
import yaml

import numpy as np
import torch as th
from utils.algo_utils import OneHot, Transform, ReplayBuffer
from utils.log_utils import get_logger, Logger
from utils.timehelper import time_left, time_str

from episode_runner import EpisodeRunner
from iql import IQL
from vdn import VDN
from qmix import QMIX

import argparse

logger = get_logger()

PROJECT_ROOT = dirname(dirname(abspath(__file__)))
results_path = os.path.join(PROJECT_ROOT, "results")
# results_path = "/home/ubuntu/data"    


def config_copy(config):
    if isinstance(config, dict):
        return {k: config_copy(v) for k, v in config.items()}
    elif isinstance(config, list):
        return [config_copy(v) for v in config]
    else:
        return deepcopy(config)


def evaluate_sequential(args, runner):
    for _ in range(args.test_nepisode):
        runner.run(test_mode=True)

    if getattr(args, "save_replay", False):
        runner.save_replay()

    runner.close_env()


def run_sequential(args, logger):
    # Init runner so we can get env info
    runner = EpisodeRunner(args=args, logger=logger)

    # Set up schemes and groups here
    env_info = runner.get_env_info()
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    args.obs_shape = env_info["obs_shape"]

    # Default/Base scheme
    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {
            "vshape": (env_info["n_actions"],),
            "group": "agents",
            "dtype": th.int,
        },
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    # For individual rewards in gymmai reward is of shape (1, n_agents)

    scheme["reward"] = {"vshape": (args.n_agents,)}
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}

    buffer = ReplayBuffer(
        scheme,
        groups,
        args.buffer_size,
        env_info["episode_limit"] + 1,
        preprocess=preprocess,
        device="cpu",
    )
    
    if "iql" in args.name:
        agent = IQL(args, args.obs_shape + args.n_agents, args.n_actions, logger)
    elif "vdn" in args.name:
        agent = VDN(args, args.obs_shape + args.n_agents, args.n_actions, logger)
    elif "qmix" in args.name:
        agent = QMIX(args, args.obs_shape + args.n_agents, args.n_actions, logger)
    else:
        assert(0)
    # Give runner the scheme
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, agent=agent)

    # start training
    episode = 0
    last_test_T = -args.test_interval - 1
    last_log_T = 0
    model_save_time = 0

    start_time = time.time()
    last_time = start_time

    logger.console_logger.info("Beginning training for {} timesteps".format(args.t_max))

    while runner.t_env <= args.t_max:
        # Run for a whole episode at a time
        episode_batch = runner.run(test_mode=False)
        buffer.insert_episode_batch(episode_batch)

        if buffer.can_sample(args.batch_size):
            episode_sample = buffer.sample(args.batch_size)

            # Truncate batch to only filled timesteps
            max_ep_t = episode_sample.max_t_filled()
            episode_sample = episode_sample[:, :max_ep_t]

            if episode_sample.device != args.device:
                episode_sample.to(args.device)

            agent.train(episode_sample, runner.t_env)

        # Execute test runs once in a while
        n_test_runs = max(1, args.test_nepisode // runner.batch_size)
        if (runner.t_env - last_test_T) / args.test_interval >= 1.0:
            logger.console_logger.info(
                "t_env: {} / {}".format(runner.t_env, args.t_max)
            )
            logger.console_logger.info(
                "Estimated time left: {}. Time passed: {}".format(
                    time_left(last_time, last_test_T, runner.t_env, args.t_max),
                    time_str(time.time() - start_time),
                )
            )
            last_time = time.time()

            last_test_T = runner.t_env
            for _ in range(n_test_runs):
                runner.run(test_mode=True)

        episode += args.batch_size_run

        if (runner.t_env - last_log_T) >= args.log_interval:
            logger.log_stat("episode", episode, runner.t_env)
            logger.print_recent_stats()
            last_log_T = runner.t_env

    if getattr(args, "save_model", False):
        # "results/models/{}".format(unique_token)
        logger.console_logger.info("Saving models to {}".format(args.result_path))
        agent.save(args.result_path)
    runner.close_env()
    logger.console_logger.info("Finished Training")

if __name__ == "__main__":
    # 算法设置在config/config.yaml中
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="TD3", choices=["iql", "vdn", "qmix"]) # 算法名称
    parser.add_argument("--seed", default=0, type=int)                             # 运行种子
    command_line_args = parser.parse_args()
    
    th.set_num_threads(1)

    # Load algorithm and env base configs
    with open(os.path.join(os.path.dirname(__file__), "config", "config.yaml"), "r",) as f:
        config_dict = yaml.load(f, Loader=yaml.FullLoader)

	# Setting the random seed throughout the modules
    config = config_copy(config_dict)
    config["seed"] = command_line_args.seed
    config["name"] = command_line_args.policy

    np.random.seed(config["seed"])
    th.manual_seed(config["seed"])

    # run the framework
    args = SN(**config)
    args.device = "cuda:0" 

    # setup loggers
    wrap_logger = Logger(logger)

    logger.info("Experiment Parameters:")
    experiment_params = pprint.pformat(config, indent=4, width=1)
    logger.info("\n\n" + experiment_params + "\n")

    unique_token = "{}_seed{}_{}".format(
        args.name,
        args.seed,
        datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
    )
    result_path = os.path.join(results_path, args.name, unique_token)
    os.makedirs(result_path, exist_ok=True)
    args.result_path = result_path
    wrap_logger.setup_tb(result_path)

    # Run and train
    run_sequential(args=args, logger=wrap_logger)

    # Clean up after finishing
    print("Exiting Main")
