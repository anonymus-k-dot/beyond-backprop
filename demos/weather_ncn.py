"""A zero-fit NCN linear regressor for one-hour air-temperature extrapolation."""
import argparse
import math
import re
from pathlib import Path

import torch

import ncn


CHECKPOINT = Path(__file__).resolve().parents[1] / "results/weather_ncn/model.pt"


def build():
    # In the rising and falling regimes, impose slopes +1/2 and -1/2
    # on the two nonnegative crossing outputs. The skip gives persistence.
    return dict(architecture="weather_ncn", version=1, horizon_hours=1,
                gate=torch.eye(2, dtype=torch.float64),
                displacement=torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64),
                readout=torch.tensor([1., .5, -.5], dtype=torch.float64))


@torch.inference_mode()
def forecast(model, previous, current, unit="C"):
    unit = unit.upper()
    if unit not in ("F", "C"):
        raise ValueError("Choose C or F for both readings.")
    if not all(math.isfinite(x) for x in (previous, current)):
        raise ValueError("Enter two finite temperatures.")
    values = torch.tensor([previous, current], dtype=torch.float64)
    if unit == "F":
        values = (values-32)*(5/9)
    kelvin = values + 273.15
    if (kelvin < -1e-10).any():
        raise ValueError("Readings must be at or above absolute zero.")
    kelvin = kelvin.clamp_min(0)
    changes = ncn.crossing(kelvin @ model["gate"], kelvin @ model["displacement"])
    estimate = float(torch.cat([kelvin[1:], changes]) @ model["readout"])
    if not math.isfinite(estimate) or estimate < 0:
        raise ValueError("These readings give a forecast outside the model's physical range.")
    c = estimate-273.15
    return c*9/5+32 if unit == "F" else c


NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
READING = rf"({NUMBER})\s*°?\s*([CF]?)"
HELP = ("Enter 'forecast 20 22 C' for readings one hour ago and now, in that order. "
        "Use the same location. You can also type 'forecast' for guided entry.")


class WeatherChat:
    def __init__(self):
        self.model = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
        if (self.model["architecture"], self.model["version"]) != ("weather_ncn", 1):
            raise ValueError("Expected a weather_ncn v1 checkpoint")
        self.stage = None
        self.previous = None

    def reply(self, message):
        text = message.strip()
        if text.lower() in ("forecast", "weather", "predict the weather"):
            self.stage = "previous"
            return "What was the air temperature one hour ago? Include C or F (default C)."
        if text.lower() in ("cancel", "help"):
            self.stage = None
            return HELP
        pair = re.fullmatch(rf"(?:forecast\s+)?{READING}(?:\s*,\s*|\s+){READING}", text, re.I)
        single = re.fullmatch(READING, text, re.I)
        if pair:
            a, u, b, v = pair.groups()
            unit = (u or v or "C").upper()
            if v and v.upper() != unit:
                return "Use the same unit for both readings."
        elif self.stage and single:
            b, v = single.groups()
            if self.stage == "previous":
                self.previous = (b, (v or "C").upper())
                self.stage = "current"
                return f"What is the temperature now, in {self.previous[1]}?"
            a, unit = self.previous
            if v and v.upper() != unit:
                return f"Enter the current reading in {unit}."
        else:
            return HELP
        try:
            value = forecast(self.model, float(a), float(b), unit)
        except ValueError as exc:
            self.stage = None
            return f"{exc} {HELP}"
        self.stage = None
        return f"One-hour air-temperature estimate: {value:.1f} °{unit}. Assumes half the last hourly change continues."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build(), args.out)
