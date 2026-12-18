import torch
import torch.nn as nn
from torchvision.models import alexnet, AlexNet_Weights


class EndoNet(nn.Module):
    """AlexNet + fc_tool (tool confidences) + fc8 (= fc7 ++ tool confidences) + fc_phase.

    With n_tools=0 the tool head is dropped (datasets without tool labels) and the model
    reduces to a phase-only fine-tuned AlexNet.
    forward -> (tool_logits | None, phase_logits, fc8 feature)
    """

    def __init__(self, n_phases=7, n_tools=7, pretrained=True):
        super().__init__()
        base = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features, self.avgpool = base.features, base.avgpool
        # torchvision classifier: Dropout, fc6, ReLU, Dropout, fc7, ReLU, fc1000 -> drop the last
        self.fc67 = nn.Sequential(*list(base.classifier.children())[:-1])
        self.n_tools = n_tools
        self.fc_tool = nn.Linear(4096, n_tools) if n_tools else None
        self.fc_phase = nn.Linear(4096 + n_tools, n_phases)

    def forward(self, x):
        fc7 = self.fc67(self.avgpool(self.features(x)).flatten(1))
        if self.fc_tool is None:
            return None, self.fc_phase(fc7), fc7
        tool_logits = self.fc_tool(fc7)
        fc8 = torch.cat([fc7, torch.sigmoid(tool_logits)], dim=1)
        return tool_logits, self.fc_phase(fc8), fc8

    def new_params(self):
        heads = [self.fc_phase] + ([self.fc_tool] if self.fc_tool is not None else [])
        return [p for m in heads for p in m.parameters()]
