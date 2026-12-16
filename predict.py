"""Run the saved Phase 9 LSTM on a sequence in dB."""
from pathlib import Path
import argparse
import torch
from model import SequenceModel


def load_model():
    path = Path(__file__).resolve().parent / "phase9" / "selected.pt"
    model = SequenceModel(torch.arange(8, dtype=torch.float32))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def forecast_one(model, values):
    x = torch.as_tensor(values, dtype=torch.float32)
    if x.shape != (8,) or not torch.isfinite(x).all():
        raise ValueError("Expected eight finite SNR readings in dB.")
    return model(x[None, :]).item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readings", type=float, nargs=8, help="Oldest to newest, spaced 0.5 ms apart")
    args = parser.parse_args()
    print(f"Next SNR estimate = {forecast_one(load_model(), args.readings):.3f} dB")
