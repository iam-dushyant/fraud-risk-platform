import torch, coremltools as ct
from src.model import FraudMLP
from src.data import FEATURES

bundle = torch.load("artifacts/v1/model.pt", map_location="cpu")
model = FraudMLP(len(FEATURES))
model.load_state_dict(bundle["state_dict"])
model.eval()

example = torch.zeros(1, len(FEATURES))
traced = torch.jit.trace(model, example)
mlmodel = ct.convert(
    traced,
    inputs = [ct.TensorType(name="features", shape=example.shape)],
    convert_to="mlprogram",
)
mlmodel.save("artifacts/v1/FraudRisk.mlpackage")
print("ML package saved! ... As artifacts/v1/FraudRisk.mlpackage")