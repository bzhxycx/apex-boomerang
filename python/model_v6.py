"""Compact 2-Residual-Block Actor-Critic network (v6, OBS_DIM=288, A_BLOCK=5, wide aim) for Boomerang 1v1 RL."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 288
NUM_MOVE = 17
NUM_ACT = 6
NUM_AIM = 25
NUM_DASH = 17


class BoomerangNetV6(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, qat: bool = False) -> None:
        super().__init__()
        self.qat = qat
        self.fc1 = nn.Linear(obs_dim, 256)
        self.ln1 = nn.LayerNorm(256)
        self.r1a = nn.Linear(256, 256)
        self.r1b = nn.Linear(256, 256)
        self.ln2 = nn.LayerNorm(256)
        self.r2a = nn.Linear(256, 256)
        self.r2b = nn.Linear(256, 256)
        self.ln3 = nn.LayerNorm(256)

        self.move_head = nn.Linear(256, NUM_MOVE)
        self.act_head = nn.Linear(256, NUM_ACT)
        self.aim_head = nn.Linear(256, NUM_AIM)
        self.dash_head = nn.Linear(256, NUM_DASH)
        self.value_head = nn.Linear(256, 1)

    def _lin(self, mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        if not self.qat:
            return mod(x)
        with torch.amp.autocast("cuda", enabled=False):
            w = mod.weight.float()
            sc = w.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
            wq = w + (torch.clamp(torch.round(w / sc), -127.0, 127.0) * sc - w).detach()
            b = mod.bias.float() if mod.bias is not None else None
        return F.linear(x, wq.to(x.dtype), b.to(x.dtype) if b is not None else None)

    def forward(self, x: torch.Tensor):
        h = F.silu(self.ln1(self._lin(self.fc1, x)))
        h = self.ln2(h + self._lin(self.r1b, F.silu(self._lin(self.r1a, h))))
        h = self.ln3(h + self._lin(self.r2b, F.silu(self._lin(self.r2a, h))))
        return (
            self._lin(self.move_head, h),
            self._lin(self.act_head, h),
            self._lin(self.aim_head, h),
            self._lin(self.dash_head, h),
            self._lin(self.value_head, h).squeeze(-1),
        )

    @staticmethod
    def _gumbel_sample(logits: torch.Tensor) -> torch.Tensor:
        u = torch.empty_like(logits, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6)
        return (logits.float() - torch.log(-torch.log(u))).argmax(dim=-1)

    def sample_action_only(
        self,
        obs: torch.Tensor,
        act_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        m_logits, a_logits, aim_logits, dash_logits, _ = self(obs)
        a_logits = torch.where(act_mask > 0, a_logits, -1e9)
        if deterministic:
            return torch.stack(
                [m_logits.argmax(-1), a_logits.argmax(-1), aim_logits.argmax(-1), dash_logits.argmax(-1)],
                dim=-1,
            )
        u_a = torch.empty_like(a_logits, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6)
        am = torch.where(act_mask > 0, a_logits.float() - torch.log(-torch.log(u_a)), -1e9).argmax(dim=-1)
        return torch.stack(
            [self._gumbel_sample(m_logits), am, self._gumbel_sample(aim_logits), self._gumbel_sample(dash_logits)],
            dim=-1,
        )

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        act_mask: torch.Tensor,
        actions: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        m_logits, a_logits, aim_logits, dash_logits, value = self(obs)
        a_logits = torch.where(act_mask > 0, a_logits, -1e9)

        if actions is None:
            if deterministic:
                mv = m_logits.argmax(dim=-1)
                ac = a_logits.argmax(dim=-1)
                am = aim_logits.argmax(dim=-1)
                ds = dash_logits.argmax(dim=-1)
            else:
                mv = self._gumbel_sample(m_logits)
                u_a = torch.empty_like(a_logits, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6)
                ac = torch.where(act_mask > 0, a_logits.float() - torch.log(-torch.log(u_a)), -1e9).argmax(dim=-1)
                am = self._gumbel_sample(aim_logits)
                ds = self._gumbel_sample(dash_logits)
            actions = torch.stack([mv, ac, am, ds], dim=-1)
        else:
            mv = actions[:, 0]
            ac = actions[:, 1]
            am = actions[:, 2]
            ds = actions[:, 3]

        lp_m_all = F.log_softmax(m_logits.float(), dim=-1)
        lp_a_all = F.log_softmax(a_logits.float(), dim=-1)
        lp_am_all = F.log_softmax(aim_logits.float(), dim=-1)
        lp_ds_all = F.log_softmax(dash_logits.float(), dim=-1)

        lp_m = lp_m_all.gather(-1, mv.unsqueeze(-1)).squeeze(-1)
        lp_a = lp_a_all.gather(-1, ac.unsqueeze(-1)).squeeze(-1)
        lp_am = lp_am_all.gather(-1, am.unsqueeze(-1)).squeeze(-1)
        lp_ds = lp_ds_all.gather(-1, ds.unsqueeze(-1)).squeeze(-1)

        ent_m = -(lp_m_all.exp() * lp_m_all).sum(dim=-1)
        p_a = lp_a_all.exp()
        ent_a = -(torch.where(act_mask > 0, p_a * lp_a_all, torch.zeros_like(p_a))).sum(dim=-1)
        ent_am = -(lp_am_all.exp() * lp_am_all).sum(dim=-1)
        ent_ds = -(lp_ds_all.exp() * lp_ds_all).sum(dim=-1)

        st_free = obs[:, 1] > 0.5
        st_throw = (obs[:, 2] > 0.5) | (obs[:, 3] > 0.5)
        st_recall = obs[:, 10] > 0.5
        can_dc = obs[:, 24] > 0.5

        can_move_st = (st_free | st_throw | st_recall).float()
        can_act_st = (st_free | st_recall | can_dc).float()
        use_act = (st_free | st_throw | st_recall | can_dc).float()
        # ac==5 is A_BLOCK (stationary parry), NOT HALF_MOVE
        use_move = can_move_st * ((ac == 0) | (ac == 1) | ((ac == 3) & (ds == 0))).float()
        use_aim = can_act_st * ((ac == 1) | (ac == 2)).float()
        use_dash = (st_free | st_recall).float() * (ac == 3).float()

        logp = (
            use_move * lp_m
            + use_act * lp_a
            + use_aim * lp_am
            + use_dash * lp_ds
        )
        entropy = (
            use_move * ent_m
            + 0.25 * use_act * ent_a
            + 0.08 * use_aim * ent_am
            + 0.08 * use_dash * ent_ds
        )
        return actions, logp, entropy, value, (m_logits, a_logits, aim_logits, dash_logits)
