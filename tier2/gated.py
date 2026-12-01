"""Gated max pooling for converted spiking networks (Rueckauer et al., 2017).

Spike max pooling (what a converted max-pooling network does by default) takes the
max of the binary spike tensor at every timestep independently. By Jensen's
inequality the time average of that max is at least the max of the time averages,
so the converted network forwards more activity through every window than its
source computed.

Gated max pooling keeps a running spike count for every input position and, in each
pooling window, passes only the spikes of the current leader (the input with the
highest count so far). The output stays binary and follows the input the source
would have chosen. It changes inference only: no weights change, nothing is
retrained, and it creates no additional synaptic operation.

Two variants of "current leader" are implemented so the rule can be checked
against the published records (the original implementation was not kept):

    variant="after"   the leader is chosen on counts that already include the
                      spikes of the current timestep;
    variant="before"  the leader is chosen on counts up to the previous timestep
                      (at t = 0 every count is zero and the first position wins).

Ties go to the first position in the window, which is PyTorch's max_pool2d rule.
"""
import torch
import torch.nn.functional as F

from snnbench.models import PathB_ConvertedSNN
from snnbench.specnets import SpecConvertedSNN

VARIANTS = ("after", "before")


def gated_pool(x, count, k=2, variant="after"):
    """One timestep of gated max pooling.

    x      binary spikes, [B, C, H, W]
    count  running spike count per input position, same shape, or None at t = 0
    returns (pooled spikes [B, C, H/k, W/k], updated count)
    """
    if variant == "after":
        count = x.clone() if count is None else count + x
        _, idx = F.max_pool2d(count, k, return_indices=True)
    elif variant == "before":
        prev = torch.zeros_like(x) if count is None else count
        _, idx = F.max_pool2d(prev, k, return_indices=True)
        count = prev + x
    else:
        raise ValueError(f"unknown variant {variant!r}; use one of {VARIANTS}")
    out = x.flatten(2).gather(2, idx.flatten(2)).view(idx.shape)
    return out, count


class GatedPathBConvertedSNN(PathB_ConvertedSNN):
    """Shallow backbone (MNIST family): identical to PathB_ConvertedSNN except that
    both pooling stages use the gated rule. Weights, thresholds, initial potential
    and threshold folding are inherited unchanged."""

    def __init__(self, source, cfg, variant="after"):
        super().__init__(source, cfg)
        self.variant = variant

    def forward(self, spikes):
        acc = 0.0
        c1 = c2 = None
        for t in range(self.T):
            x = spikes[t]
            x = self.sn1(self.bn1(self.conv1(x)))
            x, c1 = gated_pool(x, c1, 2, self.variant)
            x = self.sn2(self.bn2(self.conv2(x)))
            x, c2 = gated_pool(x, c2, 2, self.variant)
            x = torch.flatten(x, 1)
            x = self.sn3(self.bn3(self.fc1(x)))
            acc = acc + self.fc2(x)
        return acc / self.T


class GatedSpecConvertedSNN(SpecConvertedSNN):
    """VGG-11 (CIFAR): identical to SpecConvertedSNN except that every pooling
    stage uses the gated rule."""

    def __init__(self, source, cfg, variant="after"):
        super().__init__(source, cfg)
        self.variant = variant

    def forward(self, spikes):
        acc = 0.0
        counts = {}
        for t in range(self.T):
            x = spikes[t]
            for i, (kind, wname, nname, snname, pool) in enumerate(self.plan):
                w = getattr(self, wname)
                if kind == "out":
                    acc = acc + w(x)
                    break
                if kind == "fc":
                    x = torch.flatten(x, 1)
                x = getattr(self, snname)(getattr(self, nname)(w(x)))
                if pool:
                    x, counts[i] = gated_pool(x, counts.get(i), 2, self.variant)
        return acc / self.T


def build_gated(source, cfg, variant="after"):
    """Gated counterpart of snnbench.models.build_converted."""
    from snnbench.config import arch_for
    from snnbench.backbones import is_spec
    if is_spec(arch_for(getattr(cfg, "dataset", "mnist"))):
        return GatedSpecConvertedSNN(source, cfg, variant)
    return GatedPathBConvertedSNN(source, cfg, variant)
