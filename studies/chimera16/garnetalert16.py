"""Garnet. Does anonymous sensory context help predict support?

Strict +16 primary reply Brier with reports and screens versus
neither. Add the injured teammate's summaries to each candidate.
Wrong cycles candidate reports, preserving the injured teammate.
Team pools candidate reports. Timing removes all angular detail.
Prior repeats older bins. Rotate moves sectors by a quadrant.
Share includes all observations, Silent only estimated screens and
Deaf neither. No screen or sound estimate establishes perception.
"""

import numpy as np
from garnetnet16 import OUT, run
from garnetnet16 import features as core
from garnetsense16 import load

MAIN = ("share", "deaf", "silent", "audio", "direct", "plain")
TEST = ("wrong", "timing", "older", "rotate", "team", "step", "gun", "swap", "mirror", "solo")


def path(s, k):
    return OUT / f"garnetalert-{s}-{k}-local.npz"


def features(z, key):
    notes = z["notes"].copy()
    victim = z["v"] % 5
    index = np.arange(len(victim))
    if key in ("deaf", "silent"):
        notes[:] = False
    if key == "step":
        notes[:, :, 1] = False
    if key == "gun":
        notes[:, :, 0] = False
    if key == "older":
        notes = np.repeat(notes[:, :, :, 2:], 2, axis=3)
    if key == "rotate":
        notes = np.roll(notes, 1, axis=-1)
    flags = notes.any(-1).reshape(len(index), 5, -1)
    sectors = notes.any(3).reshape(len(index), 5, -1)
    audio = np.concatenate([flags, sectors * (key != "timing")], 2).astype("f")
    screen = z["screen"][:, :, None] * (key not in ("audio", "deaf"))
    other = np.concatenate([audio[index, victim], screen[index, victim]], 1)
    if key == "wrong":
        audio = audio[index[:, None], z["peer"]]
    if key == "team":
        audio = np.broadcast_to((audio * z["live"][..., None]).max(1, keepdims=True), audio.shape)
    return np.concatenate(
        [core(z, key), audio, screen, np.broadcast_to(other[:, None], (*audio.shape[:2], other.shape[1]))], 2
    )


if __name__ == "__main__":
    run(MAIN, TEST, load, features, path)
