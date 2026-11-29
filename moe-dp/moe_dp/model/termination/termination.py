import torch


class TerminationNet(torch.nn.Module):
    def __init__(self, obs_dim, num_experts):
        super().__init__()
        self.input_dim = obs_dim + num_experts
        self.net = torch.nn.Sequential(
            torch.nn.Linear(self.input_dim, self.input_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(self.input_dim // 2, self.input_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(self.input_dim // 2, 1),
        )
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                torch.nn.init.constant_(m.bias, 0)

    def forward(self, obs_feat, routing_vector):
        return self.net(torch.cat([obs_feat, routing_vector], dim=-1))
