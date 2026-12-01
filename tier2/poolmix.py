"""Mixed pooling on VGG-11 for the pooling-stage dose test (tier 3).

Each of VGG-11's five pooling stages is either max pooling ('M') or 2 x 2 average pooling ('A').
The architecture, the parameter names and count, and every spatial size are identical for every
mix, so between mixes only the number of max-pooling stages changes. Stages are listed in forward
order. The dose test makes the deepest k stages max and the others average ("last k"), so k = 5 is
the standard VGG-11 of the CIFAR grid and k = 0 contains no max operator at all.

The converted network pools its spikes the same way: an 'A' stage averages the spikes (linear, so
the convexity bias of Section 5.1 cannot arise there), and an 'M' stage applies either spike max
pooling or the gated rule of tier2/gated.py. With every stage 'M' the classes reduce exactly to
SpecConvertedSNN and GatedSpecConvertedSNN; poolmix_selftest() checks that.

ENERGY CAVEAT (as tier2/avgpool.py). An average-pooled stage hands the next convolution values that
are not binary, which energy.py books as multiply-accumulate residue, so the energy fields of mixed
records are not comparable with the spiking energies of the grid. Use the accuracy fields only.
"""
import torch
import torch.nn.functional as F

from snnbench.specnets import SpecQCFSSource, SpecConvertedSNN
from tier2.gated import gated_pool


def kinds_last_k(k, n=5):
    """The deepest k of n pooling stages max, the others average."""
    if not 0 <= k <= n:
        raise ValueError(f"k must lie in 0..{n}")
    return ['A'] * (n - k) + ['M'] * k


def _n_pool(plan):
    return sum(1 for p in plan if p[4])


class MixPoolQCFSSource(SpecQCFSSource):
    def __init__(self, cfg, spec, kinds):
        super().__init__(cfg, spec)
        kinds = list(kinds)
        if len(kinds) != _n_pool(self.plan) or not set(kinds) <= {'M', 'A'}:
            raise ValueError(f"kinds {kinds} do not match {_n_pool(self.plan)} pooling stages")
        self.kinds = kinds

    def forward(self, x):
        j = 0
        for kind, wname, nname, snname, pool in self.plan:
            w = getattr(self, wname)
            if kind == "out":
                return w(x)
            if kind == "fc":
                x = torch.flatten(x, 1)
            x = getattr(self, "act_" + snname)(getattr(self, nname)(w(x)))
            if pool:
                x = F.max_pool2d(x, 2) if self.kinds[j] == 'M' else F.avg_pool2d(x, 2)
                j += 1
        raise RuntimeError("plan did not terminate in an output layer")


class MixPoolConvertedSNN(SpecConvertedSNN):
    """rule = "spike" (spike max pooling at 'M' stages) or "gated" (the gated rule there)."""

    def __init__(self, source, cfg, kinds, rule="spike", variant="after"):
        super().__init__(source, cfg)
        if rule not in ("spike", "gated"):
            raise ValueError(rule)
        self.kinds, self.rule, self.variant = list(kinds), rule, variant
        if len(self.kinds) != _n_pool(self.plan):
            raise ValueError("kinds do not match the pooling stages")

    def forward(self, spikes):
        acc = 0.0
        counts = {}
        for t in range(self.T):
            x = spikes[t]
            j = 0
            for i, (kind, wname, nname, snname, pool) in enumerate(self.plan):
                w = getattr(self, wname)
                if kind == "out":
                    acc = acc + w(x)
                    break
                if kind == "fc":
                    x = torch.flatten(x, 1)
                x = getattr(self, snname)(getattr(self, nname)(w(x)))
                if pool:
                    if self.kinds[j] == 'A':
                        x = F.avg_pool2d(x, 2)
                    elif self.rule == "gated":
                        x, counts[i] = gated_pool(x, counts.get(i), 2, self.variant)
                    else:
                        x = F.max_pool2d(x, 2)
                    j += 1
        return acc / self.T
