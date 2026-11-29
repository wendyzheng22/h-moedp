import __main__
import copy
import os
import pathlib
import random
import threading

import dill
import hydra
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import wandb
from hydra.core.hydra_config import HydraConfig
from moe_dp.common.checkpoint_util import TopKCheckpointManager
from moe_dp.common.pytorch_util import dict_apply, optimizer_to
from moe_dp.dataset.base_dataset import BaseDataset
from moe_dp.env_runner.base_runner import BaseRunner
from moe_dp.model.common.lr_scheduler import get_scheduler
from moe_dp.model.termination.termination import TerminationNet
from moe_dp.policy.base_policy import BasePolicy
from omegaconf import OmegaConf
from termcolor import cprint
from torch.utils.data import DataLoader

OmegaConf.register_new_resolver("eval", eval, replace=True)
APP_ROOT = pathlib.Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent

max_steps = {
    "Mug_Cleanup_T0": 700,
    "Coffee_Preparation_T0": 1200,
    "Hammer_Cleanup_T0": 500,
    "Kitchen_T0": 1200,
    "Kitchen_Cleanup_T0": 900,
    "Table_Cleanup_T0": 1000,
}
OmegaConf.register_new_resolver("get_max_steps", lambda x: max_steps[x], replace=True)
OmegaConf.register_new_resolver("split_before_underscore", lambda x: x.split("_")[0])
OmegaConf.register_new_resolver("capitalize", lambda x: x.capitalize())


def _resolve_repo_path(path_value):
    path = pathlib.Path(path_value)
    if path.is_absolute():
        return path

    candidates = [
        APP_ROOT / path,
        REPO_ROOT / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


def _resolve_cfg_paths(cfg: OmegaConf):
    if "task" in cfg and "dataset" in cfg.task and "dataset_path" in cfg.task.dataset:
        cfg.task.dataset.dataset_path = str(
            _resolve_repo_path(cfg.task.dataset.dataset_path)
        )
    if (
        "task" in cfg
        and "env_runner" in cfg.task
        and "dataset_path" in cfg.task.env_runner
    ):
        cfg.task.env_runner.dataset_path = str(
            _resolve_repo_path(cfg.task.env_runner.dataset_path)
        )


def _get_rollout_cfg(cfg: OmegaConf):
    rollout_cfg = cfg.get("rollout")
    if rollout_cfg is None:
        rollout_cfg = OmegaConf.create()
    return rollout_cfg


def _resolve_checkpoint_path(checkpoint_path):
    if checkpoint_path is None:
        return None
    return _resolve_repo_path(checkpoint_path)


def process_batch(batch, gamma=0.99):
    next_z = torch.stack([b["next_z"] for b in batch])
    option = torch.stack([b["option"] for b in batch])
    chunk_return = torch.tensor(
        [[sum(gamma**j * float(b["rewards"][j]) for j in range(b["k"]))] for b in batch]
    ).to(next_z.device)
    executed_steps = torch.tensor([[b["k"]] for b in batch]).to(next_z.device)
    terminated = (
        torch.tensor([[b["terminated"]] for b in batch]).float().to(next_z.device)
    )
    z = torch.stack([b["z"] for b in batch])
    return {
        "z": z,
        "next_z": next_z,
        "option": option,
        "chunk_return": chunk_return,
        "executed_steps": executed_steps,
        "terminated": terminated,
    }


def compute_critic_loss(
    batch,
    critic,
    target_critic,
    termination_policy,
    proposed_option_fn,
    gamma=0.99,
    switch_cost=0.0,
):
    with torch.no_grad():
        next_z, option = batch["next_z"], batch["option"]
        _, proposed_scores, proposed_indices = proposed_option_fn(next_z.flatten(0, 1))
        proposed_option = torch.zeros_like(option.flatten(0, 1))
        proposed_option = proposed_option.scatter(
            dim=1,
            index=proposed_indices,
            src=proposed_scores,
        )
        proposed_option = proposed_option.reshape(*option.shape)
        q_continue = target_critic(next_z.flatten(-2), option.flatten(-2))
        q_switch = target_critic(next_z.flatten(-2), proposed_option.flatten(-2))
        beta = termination_policy(next_z.flatten(-2), proposed_option.flatten(-2))
        future_value = (1 - beta) * q_continue + beta * (q_switch - switch_cost)
        chunk_return, executed_steps = batch["chunk_return"], batch["executed_steps"]
        terminated = batch["terminated"]
        target = chunk_return + gamma**executed_steps * (1 - terminated) * future_value
    prediction = critic(batch["z"].flatten(-2), proposed_option.flatten(-2))
    return F.smooth_l1_loss(prediction, target)


def compute_termination_loss(
    batch, target_critic, termination_policy, proposed_option_fn
):
    with torch.no_grad():
        next_z, option = batch["next_z"], batch["option"]
        _, proposed_scores, proposed_indices = proposed_option_fn(next_z.flatten(0, 1))
        proposed_option = torch.zeros_like(option.flatten(0, 1))
        proposed_option = proposed_option.scatter(
            dim=1,
            index=proposed_indices,
            src=proposed_scores,
        )
        proposed_option = proposed_option.reshape(*option.shape)
        q_continue = target_critic(next_z.flatten(-2), option.flatten(-2))
        q_switch = target_critic(next_z.flatten(-2), proposed_option.flatten(-2))
        advantage = q_continue - q_switch
    beta = termination_policy(next_z.flatten(-2), option.flatten(-2))
    valid = 1.0 - batch["terminated"].float()
    return (valid * beta * advantage).sum() / valid.sum().clamp_min(1.0)


class TrainWorkspace:
    include_keys = ["global_step", "epoch"]
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir=None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None
        self.switch_output_dir = False

        # set seed
        seed = cfg.training.seed
        self.seed = seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # configure model
        self.model: BasePolicy = hydra.utils.instantiate(cfg.policy)

        self.ema_model: BasePolicy = None
        if cfg.training.use_ema:
            try:
                self.ema_model = copy.deepcopy(self.model)
            except Exception:
                # Some modules cannot be deep-copied, so recreate them from config.
                self.ema_model = hydra.utils.instantiate(cfg.policy)

        # configure training state
        self.global_step = 0
        self.epoch = 0

    def run_epoch(self, env_runner, device, train):
        env = env_runner.env
        n_envs = len(env_runner.env_fns)
        init_fns = env_runner.env_init_fn_dills[:n_envs]
        n_obs_steps = self.cur_model.n_obs_steps
        obs_dim = self.cur_model.obs_feature_dim
        num_experts = self.cur_model.num_experts

        trajectories = []
        env.call_each("run_dill_function", args_list=[(x,) for x in init_fns])
        obs = env.reset()
        cur_obs_dict = dict_apply(
            dict(obs), lambda x: torch.from_numpy(x).to(device=device)
        )
        env.get_reset_obj_position()
        self.cur_model.reset()
        pbar = tqdm.tqdm(
            total=env_runner.max_steps,
            desc=f"Train {env_runner.env_meta['env_name']} {self.global_step} / {self.max_train_steps}",
            leave=False,
            mininterval=env_runner.tqdm_interval_sec,
        )

        done, trajectories = False, []
        termination_count = None
        with torch.no_grad():
            z = self.cur_model.process_obs_dict(cur_obs_dict)
            gate_scores, top_k_scores, top_k_indices = (
                self.cur_model.MoE_encoder.select_experts(z.reshape(-1, obs_dim))
            )

            while not done:
                obs_dict = dict_apply(
                    dict(obs), lambda x: torch.from_numpy(x).to(device=device)
                )
                action_dict = self.cur_model.predict_action(
                    obs_dict, gate_scores, top_k_scores, top_k_indices
                )
                np_action_dict = dict_apply(
                    action_dict, lambda x: x.detach().to("cpu").numpy()
                )
                if not np.all(np.isfinite(np_action_dict["action"])):
                    raise RuntimeError("NaN or Inf action detected during rollout")
                obs, reward, done, info = env.step(np_action_dict["action"])
                next_z = self.cur_model.process_obs_dict(obs)
                option = torch.zeros(
                    top_k_indices.shape[0],
                    num_experts,
                    device=device,
                    dtype=top_k_scores.dtype,
                )

                option = option.scatter(
                    dim=1,
                    index=top_k_indices,
                    src=top_k_scores,
                ).reshape(-1, n_obs_steps, num_experts)

                trajectories.extend(
                    [
                        {
                            "z": z[i].detach(),
                            "option": option[i].detach(),
                            "next_z": next_z[i].detach(),
                            "rewards": info[i]["per_step_reward"],
                            "k": info[i]["num_steps"],
                            "terminated": info[i]["terminated"],
                        }
                        for i in range(len(info))
                    ]
                )

                if not np.all(done):
                    beta = torch.sigmoid(
                        self.terminator(next_z.flatten(-2), option.flatten(-2))
                    )
                    if train:
                        terminate = torch.bernoulli(beta.squeeze())
                    else:
                        terminate = (beta.squeeze() >= 0.5).float()

                    if termination_count is None:
                        termination_count = torch.zeros_like(terminate)
                    termination_count += 1 - terminate.detach()
                    terminate[termination_count >= 5] = 1
                    termination_count[termination_count >= 5] = 0
                    terminate = terminate.repeat(n_obs_steps, 1).T.flatten()

                    new_gate_scores, new_top_scores, new_top_indices = (
                        self.cur_model.MoE_encoder.select_experts(
                            next_z.reshape(-1, obs_dim)
                        )
                    )
                    gate_scores[terminate == 1] = new_gate_scores[terminate == 1]
                    top_k_scores[terminate == 1] = new_top_scores[terminate == 1]
                    top_k_indices[terminate == 1] = new_top_indices[terminate == 1]
                done = np.all(done)
            pbar.update(np_action_dict["action"].shape[1])
        pbar.close()
        return trajectories

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        _resolve_cfg_paths(cfg)
        rollout_cfg = _get_rollout_cfg(cfg)
        num_warmup_steps = 200
        num_epochs = 500
        num_batches = 5
        self.switch_output_dir = True
        checkpoint_path = _resolve_checkpoint_path(rollout_cfg.get("checkpoint_path"))
        checkpoint_tag = rollout_cfg.get("checkpoint_tag", "best")
        load_include_keys = ()
        load_exclude_keys = tuple(["optimizer"])

        if checkpoint_path is not None:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint file was not found: {checkpoint_path}"
                )
            print(f"Loading checkpoint {checkpoint_path}")
            self.load_checkpoint(
                path=checkpoint_path,
                include_keys=load_include_keys,
                exclude_keys=load_exclude_keys,
            )
        elif cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path(tag=checkpoint_tag)
            if lastest_ckpt_path.is_file():
                print(f"Loading checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(
                    path=lastest_ckpt_path,
                    include_keys=load_include_keys,
                    exclude_keys=load_exclude_keys,
                )
            else:
                raise FileNotFoundError(
                    f"Checkpoint tag '{checkpoint_tag}' was not found under {self.output_dir}"
                )
        else:
            raise ValueError(
                "Rollout requires a checkpoint. Set +rollout.checkpoint_path=... "
                "or enable training.resume with a valid checkpoint in the run directory."
            )
        self.switch_output_dir = False

        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)

        for p in self.model.parameters():
            p.requires_grad = False
        for p in self.ema_model.parameters():
            p.requires_grad = False

        self.cur_model = self.model
        if cfg.training.use_ema:
            self.cur_model = self.ema_model
        self.cur_model.eval()

        for p in self.cur_model.parameters():
            p.requires_grad = False

        n_obs_steps = self.cur_model.n_obs_steps
        obs_dim = self.cur_model.obs_feature_dim
        num_experts = self.cur_model.num_experts

        self.terminator = TerminationNet(
            obs_dim * n_obs_steps, num_experts * n_obs_steps
        ).to(device)
        self.critic = TerminationNet(
            obs_dim * n_obs_steps, num_experts * n_obs_steps
        ).to(device)

        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)

        gradient_accumulate_every = int(cfg.training.gradient_accumulate_every)
        if gradient_accumulate_every < 1:
            raise ValueError("training.gradient_accumulate_every must be at least 1")

        # configure dataset
        dataset: BaseDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        if not isinstance(dataset, BaseDataset):
            raise TypeError(f"dataset must be BaseDataset, got {type(dataset)}")
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        self.max_train_steps = num_epochs * num_batches

        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer,
            params=list(self.terminator.parameters()) + list(self.critic.parameters()),
        )
        optimizer_to(self.optimizer, device)
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_epochs * num_batches,
            last_epoch=self.global_step - 1,
        )

        env_runner: BaseRunner
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner, output_dir=self.output_dir, exp_name=cfg.exp_name
        )
        if env_runner is not None:
            assert isinstance(env_runner, BaseRunner)

        cfg.logging.name = str(cfg.logging.name)
        cprint("-----------------------------", "yellow")
        cprint(f"[WandB] group: {cfg.logging.group}", "yellow")
        cprint(f"[WandB] name: {cfg.logging.name}", "yellow")
        cprint("-----------------------------", "yellow")

        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging,
        )
        wandb.config.update(
            {
                "output_dir": self.output_dir,
            }
        )

        # configure checkpoint
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, "checkpoints"), **cfg.checkpoint.topk
        )
        max_train_batches = len(train_dataloader)
        if cfg.training.max_train_steps is not None:
            max_train_batches = min(max_train_batches, cfg.training.max_train_steps)

        self.optimizer.zero_grad(set_to_none=True)
        for _ in range(num_epochs):
            for _ in range(num_batches):
                trajectories = self.run_epoch(env_runner, device, train=True)
                trajectories = process_batch(trajectories)

                critic_loss = compute_critic_loss(
                    trajectories,
                    self.critic,
                    self.target_critic,
                    self.terminator,
                    self.cur_model.MoE_encoder.select_experts,
                )

                self.optimizer.zero_grad()
                critic_loss.backward()
                self.optimizer.step()

                termination_loss = compute_termination_loss(
                    trajectories,
                    self.target_critic,
                    self.terminator,
                    self.cur_model.MoE_encoder.select_experts,
                )

                self.optimizer.zero_grad()
                termination_loss.backward()
                self.optimizer.step()
                lr_scheduler.step()

                # Update target critic
                with torch.no_grad():
                    for target_p, p in zip(
                        self.target_critic.parameters(), self.critic.parameters()
                    ):
                        target_p.lerp_(p, 0.005)

                step_log = {
                    "critic_loss": critic_loss.detach().cpu(),
                    "termination_loss": termination_loss.detach().cpu(),
                    "global_step": self.global_step,
                    "epoch": self.epoch,
                    "lr": lr_scheduler.get_last_lr()[0],
                }
                step_log["train_loss"] = (
                    step_log["critic_loss"] + step_log["termination_loss"]
                )
                step_log["test_mean_score"] = -step_log["train_loss"]
                wandb_run.log(step_log, step=self.global_step)
                self.global_step += 1

            # checkpoint
            if (
                ((self.epoch + 1) % cfg.training.checkpoint_every) == 0
                or self.epoch == num_epochs - 1
            ) and cfg.checkpoint.save_ckpt:
                self.terminator.eval()
                self.critic.eval()
                self.target_critic.eval()
                with torch.no_grad():
                    trajectories = self.run_epoch(env_runner, device, train=False)
                    trajectories = process_batch(trajectories)

                    critic_loss = compute_critic_loss(
                        trajectories,
                        self.critic,
                        self.target_critic,
                        self.terminator,
                        self.cur_model.MoE_encoder.select_experts,
                    )
                    termination_loss = compute_termination_loss(
                        trajectories,
                        self.target_critic,
                        self.terminator,
                        self.cur_model.MoE_encoder.select_experts,
                    )
                    step_log["test_mean_score"] = -(
                        critic_loss + termination_loss
                    ).detach()
                print(step_log["test_mean_score"])
                # checkpointing
                if cfg.checkpoint.save_last_ckpt:
                    self.save_checkpoint()
                if cfg.checkpoint.save_last_snapshot:
                    self.save_snapshot()

                metric_dict = dict()
                for key, value in step_log.items():
                    new_key = key.replace("/", "_")
                    metric_dict[new_key] = value

                topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)

                if topk_ckpt_path is not None:
                    self.save_checkpoint(path=topk_ckpt_path)
            self.terminator.train()
            self.critic.train()
            self.target_critic.train()
            wandb_run.log(step_log, step=self.global_step)
            self.epoch += 1
            del step_log

    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir + "_termination"
            os.makedirs(output_dir, exist_ok=True)
            if self.switch_output_dir:
                output_dir = HydraConfig.get().runtime.output_dir
        return output_dir

    def save_checkpoint(
        self,
        path=None,
        tag="latest",
        exclude_keys=None,
        include_keys=None,
        use_thread=False,
    ):
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}.ckpt")
        else:
            path = pathlib.Path(path)
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ("_output_dir",)

        path.parent.mkdir(parents=False, exist_ok=True)
        payload = {"cfg": self.cfg, "state_dicts": dict(), "pickles": dict()}

        for key, value in self.__dict__.items():
            if hasattr(value, "state_dict") and hasattr(value, "load_state_dict"):
                # modules, optimizers and samplers etc
                if key not in exclude_keys:
                    if use_thread:
                        payload["state_dicts"][key] = _copy_to_cpu(value.state_dict())
                    else:
                        payload["state_dicts"][key] = value.state_dict()
            elif key in include_keys:
                payload["pickles"][key] = dill.dumps(value)
        if use_thread:
            self._saving_thread = threading.Thread(
                target=lambda: torch.save(payload, path.open("wb"), pickle_module=dill)
            )
            self._saving_thread.start()
        else:
            torch.save(payload, path.open("wb"), pickle_module=dill)

        del payload
        torch.cuda.empty_cache()
        return str(path.absolute())

    def get_checkpoint_path(self, tag="latest"):
        if tag == "latest":
            return pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}.ckpt")
        elif tag == "best":
            # the checkpoints are saved as format: epoch={}-test_mean_score={}.ckpt
            # find the best checkpoint
            checkpoint_dir = pathlib.Path(self.output_dir).joinpath("checkpoints")
            all_checkpoints = os.listdir(checkpoint_dir)
            best_ckpt = None
            best_score = -1e10
            for ckpt in all_checkpoints:
                if "latest" in ckpt:
                    continue
                score = float(ckpt.split("test_mean_score=")[1].split(".ckpt")[0])
                if score > best_score:
                    best_ckpt = ckpt
                    best_score = score
            return pathlib.Path(self.output_dir).joinpath("checkpoints", best_ckpt)
        else:
            raise NotImplementedError(f"tag {tag} not implemented")

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload["pickles"].keys()

        for key, value in payload["state_dicts"].items():
            if key not in exclude_keys:
                self.__dict__[key].load_state_dict(value, **kwargs)
        for key in include_keys:
            if key in payload["pickles"]:
                self.__dict__[key] = dill.loads(payload["pickles"][key])

    def load_checkpoint(
        self, path=None, tag="latest", exclude_keys=None, include_keys=None, **kwargs
    ):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        payload = torch.load(path.open("rb"), pickle_module=dill, map_location="cpu")
        self.load_payload(payload, exclude_keys=exclude_keys, include_keys=include_keys)
        return payload

    @classmethod
    def create_from_checkpoint(
        cls, path, exclude_keys=None, include_keys=None, **kwargs
    ):
        payload = torch.load(open(path, "rb"), pickle_module=dill)
        instance = cls(payload["cfg"])
        instance.load_payload(
            payload=payload,
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            **kwargs,
        )
        return instance

    def save_snapshot(self, tag="latest"):
        """
        Quick loading and saving for reserach, saves full state of the workspace.

        However, loading a snapshot assumes the code stays exactly the same.
        Use save_checkpoint for long-term storage.
        """
        path = pathlib.Path(self.output_dir).joinpath("snapshots", f"{tag}.pkl")
        path.parent.mkdir(parents=False, exist_ok=True)
        torch.save(self, path.open("wb"), pickle_module=dill)
        return str(path.absolute())

    @classmethod
    def create_from_snapshot(cls, path):
        return torch.load(open(path, "rb"), pickle_module=dill)


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath("moe_dp", "config")),
)
def main(cfg):
    workspace = TrainWorkspace(cfg)
    workspace.run()


if __name__ == "__main__":
    __main__.__spec__ = None
    main()
