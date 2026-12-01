"""Average-pooling counterparts of the shallow backbone, for the pooling ablation.

The source is the QCFS network of snnbench.models with both max-pooling stages
replaced by 2 x 2 average pooling, and the converted network pools its spikes the
same way. Average pooling is linear, so the time average of the pooled spikes equals
the pooled time averages and the convexity bias of spike max pooling cannot arise.

Parameter names, initialisation (Xavier, seeded) and the threshold fold are
inherited unchanged, so a seed gives the same initial weights as its max-pooling
counterpart.

ENERGY CAVEAT. Average pooling hands conv2 values in {0, 1/4, 1/2, 3/4, 1}, which
energy.py books as multiply-accumulate residue. Folding the 1/4 into conv2's weights
would make them integer accumulates, but the harness has no integer-accumulate path,
so the energy fields of these records are a pessimistic bound and must not be put
beside the spiking energies of the main grid. Use the accuracy fields only.
"""
import torch
import torch.nn.functional as F

from snnbench.models import QCFSSourceANN, PathB_ConvertedSNN


class AvgPoolQCFSSourceANN(QCFSSourceANN):
    def forward(self, x):
        x = F.avg_pool2d(self.act1(self.bn1(self.conv1(x))), 2)
        x = F.avg_pool2d(self.act2(self.bn2(self.conv2(x))), 2)
        x = torch.flatten(x, 1)
        x = self.act3(self.bn3(self.fc1(x)))
        return self.fc2(x)


class AvgPoolConvertedSNN(PathB_ConvertedSNN):
    def forward(self, spikes):
        acc = 0.0
        for t in range(self.T):
            x = spikes[t]
            x = self.sn1(self.bn1(self.conv1(x)))
            x = F.avg_pool2d(x, 2)
            x = self.sn2(self.bn2(self.conv2(x)))
            x = F.avg_pool2d(x, 2)
            x = torch.flatten(x, 1)
            x = self.sn3(self.bn3(self.fc1(x)))
            acc = acc + self.fc2(x)
        return acc / self.T
