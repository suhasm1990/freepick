"""Ground-truth labeler for the EV charging task.

This is YOUR charging policy as code. modelpick samples random situations,
renders them as text, and calls label() to get the exact expected answer, so
you get hundreds of correct examples without hand-labeling. Edit the
constants to match your charger and car.
"""

import math

VOLTS = 240
MIN_AMPS, MAX_AMPS = 6, 32  # charger limits
BATTERY_KWH = 75  # usable pack size
DEADLINE_BUFFER_H = 0.5  # start full-speed charging this early


def _minutes(t: str) -> int:
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def label(f: dict) -> dict | None:
    if f["car_soc"] >= f["target_soc"]:
        return {"action": "stop", "amps": 0, "mode": "target_reached"}

    hours_left = ((_minutes(f["depart"]) - _minutes(f["now"])) % 1440) / 60 or 24.0
    needed_kwh = (f["target_soc"] - f["car_soc"]) / 100 * BATTERY_KWH
    hours_needed = needed_kwh / (MAX_AMPS * VOLTS / 1000)
    if hours_needed >= hours_left - DEADLINE_BUFFER_H:
        return {"action": "charge", "amps": MAX_AMPS, "mode": "deadline"}

    surplus_kw = round(f["solar_kw"] - f["house_kw"], 3)
    if surplus_kw >= MIN_AMPS * VOLTS / 1000:
        amps = min(MAX_AMPS, math.floor(surplus_kw * 1000 / VOLTS))
        return {"action": "charge", "amps": amps, "mode": "solar"}

    if f["rate_period"] == "off_peak":
        return {"action": "charge", "amps": MAX_AMPS, "mode": "off_peak"}
    return {"action": "wait", "amps": 0, "mode": "wait"}
