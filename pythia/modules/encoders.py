# Copyright (c) Facebook, Inc. and its affiliates.
import os
import pickle

import torch
from torch import nn
from icecream import ic

from pythia.modules.layers import Identity
from pythia.utils.general import get_pythia_root
from pythia.utils.general import load_npy


class ImageEncoder(nn.Module):
    def __init__(self, encoder_type, in_dim, **kwargs):
        super(ImageEncoder, self).__init__()

        if encoder_type == "default":
            self.module = Identity()
            self.module.in_dim = in_dim
            self.module.out_dim = in_dim
        elif encoder_type == "finetune_faster_rcnn_fpn_fc7":
            self.module = FinetuneFasterRcnnFpnFc7(in_dim, **kwargs)
        else:
            raise NotImplementedError("Unknown Image Encoder: %s" % encoder_type)

        self.out_dim = self.module.out_dim

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class FinetuneFasterRcnnFpnFc7(nn.Module):
    def __init__(self, in_dim, weights_file, bias_file, model_data_dir):
        super(FinetuneFasterRcnnFpnFc7, self).__init__()
        pythia_root = get_pythia_root()
        model_data_dir = os.path.join(pythia_root, model_data_dir)
        if weights_file and not os.path.isabs(weights_file):
            weights_file = os.path.join(model_data_dir, weights_file)
        if bias_file and not os.path.isabs(bias_file):
            bias_file = os.path.join(model_data_dir, bias_file)

        weights = load_npy(weights_file)
        bias = None
        if bias_file:
            bias = load_npy(bias_file)
        if type(weights)==dict and "reg_module" in weights.keys():
            weights = weights["reg_module"]
        out_dim = weights.shape[0]

        if isinstance(weights, torch.Tensor):
            weights = weights.detach().cpu().numpy()
        if isinstance(bias, torch.Tensor):
            bias = bias.detach().cpu().numpy()

        if bias_file != None:
            self.lc = nn.Linear(in_dim, out_dim)
            self.lc.bias.data.copy_(torch.from_numpy(bias))
        else:
            self.lc = nn.Linear(in_dim, out_dim, bias=False)
        self.lc.weight.data.copy_(torch.from_numpy(weights))
        self.out_dim = out_dim

    def forward(self, image):
        i2 = self.lc(image)
        i3 = nn.functional.relu(i2)
        return i3
