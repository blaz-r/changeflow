import torch
from torch import Tensor
from torchmetrics import Metric
from torchmetrics.classification import MulticlassJaccardIndex
from torchmetrics.functional import confusion_matrix


class SCDMetrics(Metric):
    full_state_update = False

    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

        self.add_state(
            "confmat",
            default=torch.zeros(num_classes, num_classes),
            dist_reduce_fx="sum",
        )

    def update(
        self,
        predsA: torch.Tensor,
        targetA: torch.Tensor,
        predsB: torch.Tensor,
        targetB: torch.Tensor,
    ):
        # cat in batch dim and calc
        preds = torch.cat([predsA, predsB])
        targets = torch.cat([targetA, targetB])

        cm_batch = confusion_matrix(
            preds,
            targets,
            task="multiclass",
            num_classes=self.num_classes,
        )
        self.confmat += cm_batch

    def _compute_iou(self):
        conf = self.confmat
        device = conf.device
        conf_ch = conf[1:, 1:]

        # transfer to binary (according to literature)
        c2 = torch.zeros((2, 2), device=device)
        c2[0, 0] = conf[0, 0]
        c2[0, 1] = conf[0, :].sum() - conf[0, 0]
        c2[1, 0] = conf[:, 0].sum() - conf[0, 0]
        c2[1, 1] = conf_ch.sum()

        inter = torch.diag(c2)
        union = c2.sum(1) + c2.sum(0) - inter + 1e-12

        iou = inter / union

        return iou[1], iou.mean()

    def sc(self):
        # adapted from HySCDG, originally in DynEarthNet
        conf = self.confmat
        conf_ch = conf[1:, 1:]
        denom = conf_ch.sum(dim=0) + conf_ch.sum(dim=1)
        sc_per_class = torch.diag(conf_ch) / (1e-12 + denom)
        return sc_per_class.mean()

    def scs(self):
        # adapted from HySCDG, originally in DynEarthNet
        iou_ch, _ = self._compute_iou()
        return 0.5 * (iou_ch + self.sc())

    def _kappa_no_bg(self):
        # adapted from ScanNet
        conf = self.confmat.clone()
        # Kappa with TN excluded.
        conf[0, 0] = 0

        total = conf.sum()
        if total == 0:
            return torch.tensor(0.0, device=conf.device)

        po = torch.diag(conf).sum() / total
        pe = (conf.sum(1) @ conf.sum(0)) / (total * total)
        if pe == 1:
            return torch.tensor(0.0, device=conf.device)
        return (po - pe) / (1 - pe)

    def sek(self):
        # adapted from ScanNet
        iou_ch, _ = self._compute_iou()
        return (self._kappa_no_bg() * torch.exp(iou_ch)) / torch.e

    def fscd(self):
        # adapted from ScanNet
        conf = self.confmat
        hist_fg = conf[1:, 1:]

        pixel_sum = conf.sum()
        SC_TP = torch.diag(hist_fg).sum()

        change_pred_sum = pixel_sum - conf.sum(1)[0]
        change_label_sum = pixel_sum - conf.sum(0)[0]

        prec = SC_TP / (change_pred_sum + 1e-12)
        rec = SC_TP / (change_label_sum + 1e-12)

        return 2 * prec * rec / (prec + rec + 1e-12)

    def compute(self):
        prefix = getattr(self, "prefix", "")

        iou_ch, miou = self._compute_iou()
        return {
            f"{prefix}SCS": self.scs(),
            f"{prefix}Fscd": self.fscd(),
            f"{prefix}SeK": self.sek(),
            f"{prefix}mIoU": miou,
            f"{prefix}cIoU": iou_ch,
        }

    def items(self):
        return self.compute().items()

    def __iter__(self):
        # to support lightning log_dict
        for k, v in self.compute().items():
            yield k, v

    def __len__(self):
        return 5


class SemMIoU(Metric):
    """
    Semantic mIoU calculates IoU for change and non change and takes mean.

    This is not equal as binary CD IoU,
    since this version takes predictions from both timestamps individually into account.

    Alternatively get this metric from SCDMetric confusion matrix.
    """

    def __init__(self):
        super().__init__()
        self.miou = MulticlassJaccardIndex(num_classes=2, average="macro")

    def update(
        self, pred: tuple[Tensor, Tensor], target: tuple[Tensor, Tensor]
    ) -> None:
        binPredA = pred[0] != 0
        binPredB = pred[1] != 0

        binLabelA = target[0] != 0
        binLabelB = target[1] != 0

        self.miou.update(binPredA, binLabelA)
        self.miou.update(binPredB, binLabelB)

    def compute(self):
        return self.miou.compute()

    def reset(self):
        self.miou.reset()
