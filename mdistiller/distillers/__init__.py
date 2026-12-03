from ._base import Vanilla
from .KD import KD
from .FitNet import FitNet
from .ReviewKD import ReviewKD
from .DKD import DKD
from .LTKD import LTKD

distiller_dict = {
    "NONE": Vanilla,
    "KD": KD,
    "FITNET": FitNet,
    "REVIEWKD": ReviewKD,
    "DKD": DKD,
    "LTKD": LTKD,
}
