import torch
import torch.nn as nn
import torch.nn.functional as F

from ._base import Distiller


def ltkd_loss(dataset, logits_student, logits_teacher, inter, intra, temperature):
    pred_teacher = F.softmax(logits_teacher / temperature, dim=1)
    pred_student = F.softmax(logits_student / temperature, dim=1)

    if dataset == 'cifar100_lt':
        head_idx = torch.arange(0, 33, device=logits_student.device)
        med_idx = torch.arange(33, 67, device=logits_student.device)
        tail_idx = torch.arange(67, 100, device=logits_student.device)

    elif dataset == 'tiny_imagenet_lt':
        head_idx = torch.arange(0, 67, device=logits_student.device)
        med_idx = torch.arange(67, 134, device=logits_student.device)
        tail_idx = torch.arange(134, 200, device=logits_student.device)

    elif dataset == 'imagenet_lt':
        head_idx = torch.arange(0, 333, device=logits_student.device)
        med_idx = torch.arange(333, 667, device=logits_student.device)
        tail_idx = torch.arange(667, 1000, device=logits_student.device)


    def group_softmax(logits, idx, temperature):
        pred_group = F.softmax(logits[:, idx] / temperature, dim=1)
        return pred_group

    def group_loss(logits_student, logits_teacher, idx, temperature):
        pred_teacher_group = group_softmax(logits_teacher, idx, temperature)
        pred_student_group = group_softmax(logits_student, idx, temperature)
        loss = (F.kl_div(torch.log(pred_student_group), pred_teacher_group, size_average=False)
                * (temperature**2)
                / logits_student.shape[0])
        return loss

    head_loss = group_loss(logits_student, logits_teacher, head_idx, temperature)
    med_loss = group_loss(logits_student, logits_teacher, med_idx, temperature)
    tail_loss = group_loss(logits_student, logits_teacher, tail_idx, temperature)

    def group_sum(pred, idx):
        return pred[:, idx].sum(dim=1)

    b_teacher = torch.stack([group_sum(pred_teacher, head_idx),
                             group_sum(pred_teacher, med_idx),
                             group_sum(pred_teacher, tail_idx)],
                             dim=1)

    w_alpha, w_beta, w_gamma = b_teacher.sum(0).mean()/b_teacher.sum(0)

    weighted_b_teacher = torch.stack([group_sum(pred_teacher, head_idx)*w_alpha,
                             group_sum(pred_teacher, med_idx)*w_beta,
                             group_sum(pred_teacher, tail_idx)*w_gamma],
                             dim=1)

    weighted_b_teacher = weighted_b_teacher / weighted_b_teacher.sum(1)[:, None]


    b_student = torch.stack([group_sum(pred_student, head_idx),
                             group_sum(pred_student, med_idx),
                             group_sum(pred_student, tail_idx)],
                             dim=1)

    inter_group_loss = (F.kl_div(torch.log(b_student), weighted_b_teacher, size_average=False)
            * (temperature**2)
            / logits_student.shape[0])

    return inter*inter_group_loss + intra*(head_loss + med_loss + tail_loss)


class LTKD(Distiller):
    """Distilling Balanced Knowledge from a Biased Teacher(CVPR 2026)"""

    def __init__(self, student, teacher, cfg):
        super(LTKD, self).__init__(student, teacher)
        self.ce_loss_weight = cfg.LTKD.CE_WEIGHT
        self.inter = cfg.LTKD.INTER
        self.intra = cfg.LTKD.INTRA
        self.temperature = cfg.LTKD.TEMPERATURE
        self.warmup = cfg.LTKD.WARMUP
        self.dataset = cfg.DATASET.TYPE

    def forward_train(self, image, target, **kwargs):
        logits_student, _ = self.student(image)
        with torch.no_grad():
            logits_teacher, _ = self.teacher(image)

        loss_ce = self.ce_loss_weight * F.cross_entropy(logits_student, target)
        loss_ltkd = min(kwargs["epoch"] / self.warmup, 1.0) * ltkd_loss(
            self.dataset,
            logits_student,
            logits_teacher,
            self.inter,
            self.intra,
            self.temperature,
        )

        losses_dict = {
            "loss_ce": loss_ce,
            "loss_kd": loss_ltkd,
        }
        return logits_student, losses_dict
