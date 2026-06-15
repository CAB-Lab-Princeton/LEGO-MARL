import time
import os
import numpy as np
import torch
import wandb
import imageio
from tensorboardX import SummaryWriter
from onpolicy.utils.shared_buffer import SharedReplayBuffer
from onpolicy.algorithms.cross_valid.cross_valid_policy import CrossValidPolicy
from onpolicy.algorithms.cross_valid.cross_valid_trainer import CrossValidTrainer


def _t2n(x):
    return x.detach().cpu().numpy()


class MPERunner_shared_cross_valid(object):
    """
    Runner class for LEGO-vs-baseline cross-validation in simple_tag.
    Uses CrossValidPolicy (LEGO + baseline hybrid) and CrossValidTrainer.
    """
    def __init__(self, config):
        self.all_args = config['all_args']
        self.envs = config['envs']
        self.eval_envs = config['eval_envs']
        self.device = config['device']
        self.num_agents = config['num_agents']
        if config.__contains__("render_envs"):
            self.render_envs = config['render_envs']

        # parameters
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.use_centralized_V = self.all_args.use_centralized_V
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.n_render_rollout_threads = self.all_args.n_render_rollout_threads
        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay
        self.hidden_size = self.all_args.hidden_size
        self.use_wandb = self.all_args.use_wandb
        self.use_render = self.all_args.use_render
        self.recurrent_N = self.all_args.recurrent_N

        self.use_render_during = self.all_args.use_render_during
        self.use_gifs = self.all_args.save_gifs
        self.num_good = self.all_args.num_good
        self.num_adversaries = self.all_args.num_adversaries
        self.num_agents = self.num_good + self.num_adversaries

        # interval
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.log_interval = self.all_args.log_interval

        # dir
        self.model_dir = self.all_args.model_dir

        if self.use_render:
            self.run_dir = config["run_dir"]
            self.gif_dir = str(self.run_dir / 'gifs')
            if not os.path.exists(self.gif_dir):
                os.makedirs(self.gif_dir)
        else:
            if self.use_wandb:
                self.save_dir = str(wandb.run.dir)
                self.run_dir = str(wandb.run.dir)
            else:
                self.run_dir = config["run_dir"]
                self.log_dir = str(self.run_dir / 'logs')
                if not os.path.exists(self.log_dir):
                    os.makedirs(self.log_dir)
                self.writter = SummaryWriter(self.log_dir)
                self.save_dir = str(self.run_dir / 'models')
                if not os.path.exists(self.save_dir):
                    os.makedirs(self.save_dir)

        # ---- Policy ----
        share_observation_space = self.envs.share_observation_space[0] if self.use_centralized_V else self.envs.observation_space[0]

        print("obs_space: ", self.envs.observation_space)
        print("share_obs_space: ", self.envs.share_observation_space)
        print("act_space: ", self.envs.action_space)

        self.policy = CrossValidPolicy(
            self.all_args,
            self.envs.observation_space[0],
            share_observation_space,
            self.envs.action_space[0],
            device=self.device
        )

        if self.model_dir is not None:
            self.restore(self.model_dir)

        # ---- Trainer ----
        self.trainer = CrossValidTrainer(self.all_args, self.policy, device=self.device)

        # ---- Buffer (use standard SharedReplayBuffer) ----
        self.buffer = SharedReplayBuffer(
            self.all_args,
            self.num_agents,
            self.envs.observation_space[0],
            share_observation_space,
            self.envs.action_space[0],
        )

    def run(self):
        self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            for step in range(self.episode_length):
                # Sample actions
                values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect(step)

                # Observe reward and next obs
                obs, rewards, dones, infos = self.envs.step(actions_env)

                data = obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic

                # insert data into buffer
                self.insert(data)

            # compute return and update network
            self.compute()
            train_infos = self.train()

            # post process
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            # save model
            if (episode % self.save_interval == 0 or episode == episodes - 1):
                self.save()

            # log information
            if episode % self.log_interval == 0:
                end = time.time()
                print("\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"
                        .format(self.all_args.scenario_name,
                                self.algorithm_name,
                                self.experiment_name,
                                episode,
                                episodes,
                                total_num_steps,
                                self.num_env_steps,
                                int(total_num_steps / (end - start))))

                if self.env_name == "MPE":
                    env_infos = {}
                    for agent_id in range(self.num_agents):
                        idv_rews = []
                        for info in infos:
                            if 'individual_reward' in info[agent_id].keys():
                                idv_rews.append(info[agent_id]['individual_reward'])
                        agent_k = 'agent%i/individual_rewards' % agent_id
                        env_infos[agent_k] = idv_rews

                train_infos["average_episode_rewards"] = np.mean(self.buffer.rewards) * self.episode_length
                print("average episode rewards is {}".format(train_infos["average_episode_rewards"]))
                self.log_train(train_infos, total_num_steps)
                self.log_env(env_infos, total_num_steps)

            # eval
            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    def warmup(self):
        # reset env
        obs = self.envs.reset()

        # replay buffer
        if self.use_centralized_V:
            # Build centralized observation: for each env, concatenate all agents' obs
            # obs is expected shape/list: [n_rollout_threads][num_agents][obs_dim]
            try:
                n_envs = len(obs)
            except Exception:
                obs = np.array(obs)
                n_envs = obs.shape[0]

            # determine centralized obs dim from env's share_observation_space
            try:
                cent_shape = self.envs.share_observation_space[0].shape[0]
            except Exception:
                # fallback: compute from single-agent obs dims
                single_obs = np.array(obs[0][0])
                cent_shape = single_obs.size * self.num_agents

            share_obs = np.zeros((n_envs, self.num_agents, cent_shape), dtype=np.float32)
            for env_i in range(n_envs):
                # gather per-agent obs in this env
                per_env = [np.array(o, dtype=np.float32) for o in obs[env_i]]
                flat = np.concatenate(per_env, axis=-1)
                for agent_i in range(self.num_agents):
                    share_obs[env_i, agent_i] = flat
        else:
            share_obs = np.array(obs, dtype=np.float32)

        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = np.array(obs, dtype=np.float32).copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        value, action, action_log_prob \
            = self.trainer.policy.get_actions(
                np.concatenate(self.buffer.share_obs[step]),
                np.concatenate(self.buffer.obs[step]),
                np.concatenate(self.buffer.masks[step]))

        # [self.envs, agents, dim]
        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))

        # rearrange action
        if self.envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
            for i in range(self.envs.action_space[0].shape):
                uc_actions_env = np.eye(self.envs.action_space[0].high[i] + 1)[actions[:, :, i]]
                if i == 0:
                    actions_env = uc_actions_env
                else:
                    actions_env = np.concatenate((actions_env, uc_actions_env), axis=2)
        elif self.envs.action_space[0].__class__.__name__ == 'Discrete':
            actions_env = np.squeeze(np.eye(self.envs.action_space[0].n)[actions], 2)
        elif self.envs.action_space[0].__class__.__name__ == 'Box':
            actions_env = actions
        else:
            raise NotImplementedError

        return values, actions, action_log_probs, None, None, actions_env

    def insert(self, data):
        obs, rewards, dones, infos, values, actions, action_log_probs, _, _ = data

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

        if self.use_centralized_V:
            # Build centralized observation per env by concatenating all agents' obs
            try:
                n_envs = len(obs)
            except Exception:
                obs = np.array(obs)
                n_envs = obs.shape[0]

            try:
                cent_shape = self.envs.share_observation_space[0].shape[0]
            except Exception:
                single_obs = np.array(obs[0][0])
                cent_shape = single_obs.size * self.num_agents

            share_obs = np.zeros((n_envs, self.num_agents, cent_shape), dtype=np.float32)
            for env_i in range(n_envs):
                per_env = [np.array(o, dtype=np.float32) for o in obs[env_i]]
                flat = np.concatenate(per_env, axis=-1)
                for agent_i in range(self.num_agents):
                    share_obs[env_i, agent_i] = flat
        else:
            share_obs = np.array(obs, dtype=np.float32)

        rnn_states = np.zeros(
            (self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size),
            dtype=np.float32)
        rnn_states_critic = np.zeros_like(rnn_states)

        self.buffer.insert(share_obs, obs, rnn_states, rnn_states_critic, actions, action_log_probs, values, rewards, masks)

    @torch.no_grad()
    def compute(self):
        """Calculate returns for the collected data."""
        self.trainer.prep_rollout()
        # get_values expects flattened (n_rollout * n_agents, obs_dim) inputs, matching how
        # obs is passed during collect(); concatenate the leading rollout/agent dims here.
        next_values = self.trainer.policy.get_values(
            np.concatenate(self.buffer.share_obs[-1]),
            np.concatenate(self.buffer.obs[-1]),
            np.concatenate(self.buffer.masks[-1]))
        next_values = _t2n(next_values)
        self.buffer.compute_returns(next_values, self.trainer.value_normalizer)

    def train(self):
        """Train policies with data in buffer."""
        self.trainer.prep_training()
        train_infos = self.trainer.train(self.buffer)
        self.buffer.after_update()
        return train_infos

    def save(self, episode=0):
        """Save policy's actor and critic networks."""
        # Re-create the save directory if it is missing (e.g. evicted mid-run on a
        # networked filesystem) so a long training run can't crash at save time.
        os.makedirs(self.save_dir, exist_ok=True)
        policy_actor_adversary = self.trainer.policy.actor_adversary
        torch.save(policy_actor_adversary.state_dict(), str(self.save_dir) + "/actor_adversary.pt")
        policy_actor_good = self.trainer.policy.actor_good
        torch.save(policy_actor_good.state_dict(), str(self.save_dir) + "/actor_good.pt")
        if not self.all_args.use_render:
            policy_critic_adversary = self.trainer.policy.critic_adversary
            torch.save(policy_critic_adversary.state_dict(), str(self.save_dir) + "/critic_adversary.pt")
            policy_critic_good = self.trainer.policy.critic_good
            torch.save(policy_critic_good.state_dict(), str(self.save_dir) + "/critic_good.pt")

    def restore(self, model_dir):
        """Restore policy's networks from a saved model."""
        policy_actor_adversary_state_dict = torch.load(str(model_dir) + '/actor_adversary.pt')
        self.policy.actor_adversary.load_state_dict(policy_actor_adversary_state_dict)
        policy_actor_good_state_dict = torch.load(str(model_dir) + '/actor_good.pt')
        self.policy.actor_good.load_state_dict(policy_actor_good_state_dict)
        if not self.all_args.use_render:
            policy_critic_adversary_state_dict = torch.load(str(model_dir) + '/critic_adversary.pt')
            self.policy.critic_adversary.load_state_dict(policy_critic_adversary_state_dict)
            policy_critic_good_state_dict = torch.load(str(model_dir) + '/critic_good.pt')
            self.policy.critic_good.load_state_dict(policy_critic_good_state_dict)

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        eval_obs = self.eval_envs.reset()

        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, *self.buffer.rnn_states.shape[2:]), dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        for eval_step in range(self.episode_length):
            self.trainer.prep_rollout()
            eval_action = self.trainer.policy.act(
                np.concatenate(eval_obs),
                np.concatenate(eval_rnn_states),
                np.concatenate(eval_masks),
                deterministic=True)
            eval_actions = np.array(np.split(_t2n(eval_action), self.n_eval_rollout_threads))

            if self.eval_envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
                for i in range(self.eval_envs.action_space[0].shape):
                    eval_uc_actions_env = np.eye(self.eval_envs.action_space[0].high[i] + 1)[eval_actions[:, :, i]]
                    if i == 0:
                        eval_actions_env = eval_uc_actions_env
                    else:
                        eval_actions_env = np.concatenate((eval_actions_env, eval_uc_actions_env), axis=2)
            elif self.eval_envs.action_space[0].__class__.__name__ == 'Discrete':
                eval_actions_env = np.squeeze(np.eye(self.eval_envs.action_space[0].n)[eval_actions], 2)
            elif self.envs.action_space[0].__class__.__name__ == 'Box':
                eval_actions_env = eval_actions
            else:
                raise NotImplementedError

            eval_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions_env)
            eval_episode_rewards.append(eval_rewards)

            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)

        eval_episode_rewards = np.array(eval_episode_rewards)
        eval_env_infos = {}
        eval_env_infos['eval_average_episode_rewards'] = np.sum(np.array(eval_episode_rewards), axis=0)
        eval_average_episode_rewards = np.mean(eval_env_infos['eval_average_episode_rewards'])
        print("eval average episode rewards of agent: " + str(eval_average_episode_rewards))
        self.log_env(eval_env_infos, total_num_steps)

    @torch.no_grad()
    def render(self):
        """Visualize the env."""
        assert self.n_rollout_threads == 1, "Only support single rollout thread for rendering"
        envs = self.envs

        all_frames = []
        average_episode_rewards = []
        for episode in range(self.all_args.render_episodes):
            obs = envs.reset()
            if self.all_args.save_gifs:
                image = envs.render('rgb_array')[0][0]
                all_frames.append(image)
            else:
                envs.render('human')

            rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)

            episode_rewards = []

            for step in range(self.episode_length):
                calc_start = time.time()

                self.trainer.prep_rollout()
                action = self.trainer.policy.act(
                    np.concatenate(obs),
                    np.concatenate(rnn_states),
                    np.concatenate(masks),
                    deterministic=True)
                actions = np.array(np.split(_t2n(action), self.n_rollout_threads))

                if envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
                    for i in range(envs.action_space[0].shape):
                        uc_actions_env = np.eye(envs.action_space[0].high[i] + 1)[actions[:, :, i]]
                        if i == 0:
                            actions_env = uc_actions_env
                        else:
                            actions_env = np.concatenate((actions_env, uc_actions_env), axis=2)
                elif envs.action_space[0].__class__.__name__ == 'Discrete':
                    actions_env = np.squeeze(np.eye(envs.action_space[0].n)[actions], 2)
                elif envs.action_space[0].__class__.__name__ == 'Box':
                    actions_env = actions
                else:
                    raise NotImplementedError

                obs, rewards, dones, infos = envs.step(actions_env)
                episode_rewards.append(rewards)

                if self.all_args.save_gifs:
                    image = envs.render('rgb_array')[0][0]
                    all_frames.append(image)
                    calc_end = time.time()
                    elapsed = calc_end - calc_start
                    if elapsed < self.all_args.ifi:
                        time.sleep(self.all_args.ifi - elapsed)
                else:
                    envs.render('human')

            episode_rewards = np.array(episode_rewards)
            render_avg_ep_reward = np.mean(np.sum(episode_rewards, axis=0))
            print(f"(Render) average episode rewards is: {render_avg_ep_reward}")
            average_episode_rewards.append(render_avg_ep_reward)

        if self.all_args.save_gifs:
            imageio.mimsave(str(self.gif_dir) + '/render.gif', all_frames, duration=self.all_args.ifi, loop=0)
        print(f"(Render) average episode rewards across {self.all_args.render_episodes} trials is: {np.mean(average_episode_rewards)}")
        print(f"(Render) The std of average episode rewards across {self.all_args.render_episodes} trials is: {np.std(average_episode_rewards)}")

    def log_train(self, train_infos, total_num_steps):
        for k, v in train_infos.items():
            if self.use_wandb:
                wandb.log({k: v}, step=total_num_steps)
            else:
                self.writter.add_scalars(k, {k: v}, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        for k, v in env_infos.items():
            if len(v) > 0:
                if self.use_wandb:
                    wandb.log({k: np.mean(v)}, step=total_num_steps)
                else:
                    self.writter.add_scalars(k, {k: np.mean(v)}, total_num_steps)
