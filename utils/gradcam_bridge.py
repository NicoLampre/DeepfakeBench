import torch.nn as nn


class DeepfakeBenchWrapper(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, x):
        data_dict = {'image': x}
        pred_dict = self.detector(data_dict, inference=True)
        return pred_dict['cls']


def get_target_layers(wrapped_model, detector_name):
    name = detector_name.lower()
    detector = wrapped_model.detector

    if name in ('xception', 'f3net'):
        return [detector.backbone.conv4]
    else:
        raise ValueError(f"Detector '{detector_name}' non supportato nello switch.")