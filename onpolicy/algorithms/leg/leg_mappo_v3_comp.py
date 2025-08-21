import numpy as np
import torch
import torch.nn as nn
from onpolicy.utils.util import get_gard_norm, huber_loss, mse_loss
from onpolicy.utils.valuenorm import ValueNorm
from onpolicy.algorithms.utils.util import check
from onpolicy.utils.graph_util import GraphEncoder_spread

class LEG_MAPPO_v3_comp():
    """
    Trainer class for LEG-MAPPO to update policies.
    :param args: (argparse.Namespace) arguments containing relevant model, policy, and env information.
    :param policy: (LEG_MAPPO_Policy) policy to update.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self,
                 args,
                 policy,
                 device=torch.device("cpu")):

        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.policy = policy

        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.data_chunk_length = args.data_chunk_length
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm       
        self.huber_delta = args.huber_delta

        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent = args.use_naive_recurrent_policy
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss
        self._use_huber_loss = args.use_huber_loss
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks
        self._use_policy_active_masks = args.use_policy_active_masks
        
        assert (self._use_popart and self._use_valuenorm) == False, ("self._use_popart and self._use_valuenorm can not be set True simultaneously")
        
        if self._use_popart:
            self.value_normalizer = self.policy.critic.v_out   # TODO: check here
        elif self._use_valuenorm:
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None
            
        # kevin: Add graph encoder, generate the graph from the observation
        if args.scenario_name == 'simple_spread':
            self.graph_encoder = GraphEncoder_spread(args,device=self.device)
        else:
            self.graph_encoder = GraphEncoder_spread(args,device=self.device)

        self.algorithm_name = args.algorithm_name
        self.n_agent = args.num_adversaries + args.num_good
        self.num_good = args.num_good
        self.num_adversaries = args.num_adversaries

    def cal_value_loss(self, values, value_preds_batch, return_batch, active_masks_batch):
        """
        Calculate value function loss.
        :param values: (torch.Tensor) value function predictions.
        :param value_preds_batch: (torch.Tensor) "old" value  predictions from data batch (used for value clip loss)
        :param return_batch: (torch.Tensor) reward to go returns.
        :param active_masks_batch: (torch.Tensor) denotes if agent is active or dead at a given timesep.

        :return value_loss: (torch.Tensor) value function loss.
        """
        # kevin: since the agent share the same value
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param,
                                                                                        self.clip_param)
        if self._use_popart or self._use_valuenorm:
            # kevin: the reward is shared
            self.value_normalizer.update(return_batch)
            error_clipped = self.value_normalizer.normalize(return_batch) - value_pred_clipped
            error_original = self.value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self._use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        if self._use_value_active_masks:
            value_loss = (value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            value_loss = value_loss.mean()

        return value_loss

    def ppo_update(self, sample, update_actor=True):
        """
        Update actor and critic networks.
        :param sample: (Tuple) contains data batch with which to update networks.
        :update_actor: (bool) whether to update actor network.

        :return value_loss: (torch.Tensor) value function loss.
        :return critic_grad_norm: (torch.Tensor) gradient norm from critic up9date.
        ;return policy_loss: (torch.Tensor) actor(policy) loss value.
        :return dist_entropy: (torch.Tensor) action entropies.
        :return actor_grad_norm: (torch.Tensor) gradient norm from actor update.
        :return imp_weights: (torch.Tensor) importance sampling weights.
        """
        if len(sample) == 12:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch = sample
        else:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, _ = sample

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        num_rollout = old_action_log_probs_batch.size(0) // self.n_agent
        old_action_log_probs_batch = old_action_log_probs_batch.view(num_rollout, self.n_agent, -1) 
        
        old_action_log_probs_batch_adversary = old_action_log_probs_batch[:, :self.num_adversaries, :].reshape(-1, *old_action_log_probs_batch.shape[2:])  
        old_action_log_probs_batch_good = old_action_log_probs_batch[:, self.num_adversaries:, :].reshape(-1, *old_action_log_probs_batch.shape[2:])  
        
        adv_targ = check(adv_targ).to(**self.tpdv)
        adv_targ = adv_targ.view(num_rollout, self.n_agent, -1)
        adv_targ_adversary = adv_targ[:, :self.num_adversaries, :].reshape(-1, *adv_targ.shape[2:])  
        adv_targ_good = adv_targ[:, self.num_adversaries:, :].reshape(-1, *adv_targ.shape[2:])

        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        value_preds_batch = value_preds_batch.view(num_rollout, self.n_agent, -1)
        value_preds_batch_adversary = value_preds_batch[:, :self.num_adversaries, :].reshape(-1, *value_preds_batch.shape[2:])  
        value_preds_batch_good = value_preds_batch[:, self.num_adversaries:, :].reshape(-1, *value_preds_batch.shape[2:])
        
        return_batch = check(return_batch).to(**self.tpdv)
        return_batch = return_batch.view(num_rollout, self.n_agent, -1)
        return_batch_adversary = return_batch[:, :self.num_adversaries, :].reshape(-1, *return_batch.shape[2:])  
        return_batch_good = return_batch[:, self.num_adversaries:, :].reshape(-1, *return_batch.shape[2:])
        
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)
        active_masks_batch = active_masks_batch.view(num_rollout, self.n_agent, -1)
        active_masks_batch_adversary = active_masks_batch[:, :self.num_adversaries, :].reshape(-1, *active_masks_batch.shape[2:])  
        active_masks_batch_good = active_masks_batch[:, self.num_adversaries:, :].reshape(-1, *active_masks_batch.shape[2:])
        
        # Reshape to do in a single forward pass for all steps
        values_good, values_adversary, action_log_probs_good, action_log_probs_adversary, dist_entropy_good, dist_entropy_adversary \
            = self.policy.evaluate_actions(share_obs_batch,
            obs_batch,
            self.graph_encoder,
            rnn_states_batch, 
            rnn_states_critic_batch, 
            actions_batch, 
            masks_batch, 
            available_actions_batch,
            active_masks_batch)
            
        # actor update
        imp_weights_good = torch.exp(action_log_probs_good - old_action_log_probs_batch_good)
        imp_weights_adversary = torch.exp(action_log_probs_adversary - old_action_log_probs_batch_adversary)

        surr1_good = imp_weights_good * adv_targ_good
        surr2_good = torch.clamp(imp_weights_good, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ_good
        
        surr1_adversary = imp_weights_adversary * adv_targ_adversary
        surr2_adversary = torch.clamp(imp_weights_adversary, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ_adversary

        if self._use_policy_active_masks:
            policy_action_loss_good = (-torch.sum(torch.min(surr1_good, surr2_good),
                                             dim=-1,
                                             keepdim=True) * active_masks_batch_good).sum() / active_masks_batch_good.sum()
            policy_action_loss_adversary = (-torch.sum(torch.min(surr1_adversary, surr2_adversary),
                                             dim=-1,
                                             keepdim=True) * active_masks_batch_adversary).sum() / active_masks_batch_adversary.sum()
        else:
            policy_action_loss_good = -torch.sum(torch.min(surr1_good, surr2_good), dim=-1, keepdim=True).mean()
            policy_action_loss_adversary = -torch.sum(torch.min(surr1_adversary, surr2_adversary), dim=-1, keepdim=True).mean()

        policy_loss_good = policy_action_loss_good
        policy_loss_adversary = policy_action_loss_adversary
        
        self.policy.actor_optimizer_good.zero_grad()
        self.policy.actor_optimizer_adversary.zero_grad()

        if update_actor:
            (policy_loss_good - dist_entropy_good * self.entropy_coef).backward()
            (policy_loss_adversary - dist_entropy_adversary * self.entropy_coef).backward()

        if self._use_max_grad_norm:
            actor_grad_norm_good = nn.utils.clip_grad_norm_(self.policy.actor_good.parameters(), self.max_grad_norm)
            actor_grad_norm_adversary = nn.utils.clip_grad_norm_(self.policy.actor_adversary.parameters(), self.max_grad_norm)
        else:
            actor_grad_norm_good = get_gard_norm(self.policy.actor_good.parameters())
            actor_grad_norm_adversary = get_gard_norm(self.policy.actor_adversary.parameters())

        self.policy.actor_optimizer_good.step()
        self.policy.actor_optimizer_adversary.step()

        # critic update
        value_loss_good = self.cal_value_loss(values_good, value_preds_batch_good, return_batch_good, active_masks_batch_good)
        value_loss_adversary = self.cal_value_loss(values_adversary, value_preds_batch_adversary, return_batch_adversary, active_masks_batch_adversary)

        self.policy.critic_optimizer_good.zero_grad()
        self.policy.critic_optimizer_adversary.zero_grad()

        (value_loss_good * self.value_loss_coef).backward()
        (value_loss_adversary * self.value_loss_coef).backward()

        if self._use_max_grad_norm:
            critic_grad_norm_good = nn.utils.clip_grad_norm_(self.policy.critic_good.parameters(), self.max_grad_norm)
            critic_grad_norm_adversary = nn.utils.clip_grad_norm_(self.policy.critic_adversary.parameters(), self.max_grad_norm)
        else:
            critic_grad_norm_good = get_gard_norm(self.policy.critic_good.parameters())
            critic_grad_norm_adversary = get_gard_norm(self.policy.critic_adversary.parameters())

        self.policy.critic_optimizer_good.step()
        self.policy.critic_optimizer_adversary.step()

        return value_loss_good, critic_grad_norm_good, policy_loss_good, dist_entropy_good, actor_grad_norm_good, imp_weights_good, \
               value_loss_adversary, critic_grad_norm_adversary, policy_loss_adversary, dist_entropy_adversary, actor_grad_norm_adversary, imp_weights_adversary

    def train(self, buffer, update_actor=True):
        """
        Perform a training update using minibatch GD.
        :param buffer: (SharedReplayBuffer) buffer containing training data.
        :param update_actor: (bool) whether to update actor network.

        :return train_info: (dict) contains information regarding training update (e.g. loss, grad norms, etc).
        """
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)
        

        train_info = {}

        train_info['value_loss_good'] = 0
        train_info['value_loss_adversary'] = 0
        train_info['policy_loss_good'] = 0
        train_info['policy_loss_adversary'] = 0
        train_info['dist_entropy_good'] = 0
        train_info['dist_entropy_adversary'] = 0
        train_info['actor_grad_norm_good'] = 0
        train_info['actor_grad_norm_adversary'] = 0
        train_info['critic_grad_norm_good'] = 0
        train_info['critic_grad_norm_adversary'] = 0
        train_info['ratio'] = 0

        for _ in range(self.ppo_epoch):
            if self._use_recurrent_policy:
                data_generator = buffer.recurrent_generator(advantages, self.num_mini_batch, self.data_chunk_length)
            elif self._use_naive_recurrent:
                data_generator = buffer.naive_recurrent_generator(advantages, self.num_mini_batch)
            else:
                data_generator = buffer.feed_forward_generator(advantages, self.num_mini_batch)

            for sample in data_generator:

                value_loss_good, critic_grad_norm_good, policy_loss_good, dist_entropy_good, actor_grad_norm_good, imp_weights_good, \
                value_loss_adversary, critic_grad_norm_adversary, policy_loss_adversary, dist_entropy_adversary, actor_grad_norm_adversary, imp_weights_adversary \
                    = self.ppo_update(sample, update_actor)

                train_info['value_loss_good'] += value_loss_good.item()
                train_info['value_loss_adversary'] += value_loss_adversary.item()
                train_info['policy_loss_good'] += policy_loss_good.item()
                train_info['policy_loss_adversary'] += policy_loss_adversary.item()
                train_info['dist_entropy_good'] += dist_entropy_good.item()
                train_info['dist_entropy_adversary'] += dist_entropy_adversary.item()
                train_info['actor_grad_norm_good'] += actor_grad_norm_good
                train_info['actor_grad_norm_adversary'] += actor_grad_norm_adversary
                train_info['critic_grad_norm_good'] += critic_grad_norm_good
                train_info['critic_grad_norm_adversary'] += critic_grad_norm_adversary
                train_info['ratio'] += imp_weights_good.mean() + imp_weights_adversary.mean()

        num_updates = self.ppo_epoch * self.num_mini_batch

        for k in train_info.keys():
            train_info[k] /= num_updates
 
        return train_info

    def prep_training(self):
        self.policy.actor_good.train()
        self.policy.actor_adversary.train()
        self.policy.critic_good.train()
        self.policy.critic_adversary.train()

    def prep_rollout(self):
        self.policy.actor_good.eval()
        self.policy.actor_adversary.eval()
        self.policy.critic_good.eval()
        self.policy.critic_adversary.eval()
