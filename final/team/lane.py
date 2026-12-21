"""Validated CoordConv inference using the shared JetBot deployment format."""


class TeamLane:
    def __init__(self, folder):
        from project7.team.road_following.deploy import load_predictor, sanity_check

        self.model, self.manifest, self.device = load_predictor(folder, use_trt=True)
        sanity_check(folder, self.model, self.manifest, self.device, tolerance_px=2.)

    def predict(self, frame):
        import torch
        from project7.team.road_following.model import preprocess_bgr

        tensor = preprocess_bgr(frame, self.manifest["coord_channels"], self.device)
        with torch.no_grad():
            return self.model(tensor).detach().cpu().numpy()[0]
