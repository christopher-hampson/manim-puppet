"""Demo: Ollie the octopus. A puppet with eight mesh-deformed tentacles and no arms or legs.

Render with::

    uv run manim -pql examples/ollie_demo.py OllieDemo
"""
from pathlib import Path

import numpy as np
from manim import *

from manim_puppet import MotionTrack, Puppet, Reach, ReleaseLimb, SetPose, lipsync_cached

ASSETS = Path(__file__).parent / "assets"
TENTACLES = [f"front_{i}" for i in range(1, 5)] + [f"back_{i}" for i in range(1, 5)]


def idle_sway(puppet: Puppet, busy: set, amount: float = 0.16):
    """Keep every tentacle not listed in ``busy`` drifting gently around its rest pose.

    The targets are set before the puppet's own clock renders the frame, so
    all eight tentacles cost one render, not eight.
    """
    rng = np.random.default_rng(3)
    phase = {name: rng.uniform(0, TAU) for name in TENTACLES}
    speed = {name: rng.uniform(1.4, 2.2) for name in TENTACLES}
    clock = [0.0]

    def sway(mob, dt):
        clock[0] += dt
        t = clock[0]
        for name in TENTACLES:
            if name in busy:
                continue
            tip = puppet.to_scene(np.array([*puppet.limbs[name].rest_joints[-1], 0.0]))
            w, p = speed[name], phase[name]
            puppet.limb_targets[name] = tip + amount * np.array([np.sin(w * t + p),
                                                                 0.6 * np.cos(1.3 * w * t + p), 0])

    puppet.add_updater(sway, index=0)   # before the puppet's own tick renders
    return sway


class OllieDemo(Scene):
    def construct(self):
        self.camera.background_color = "#d9ecf2"
        ollie = Puppet(ASSETS / "ollie.puppet.toml", auto_blink=True).shift(LEFT * 2.2)
        busy: set = set()
        idle_sway(ollie, busy)
        self.add(ollie)
        self.wait(1)

        # expressions: the face slides across the dome when the head turns
        self.play(SetPose(ollie, head_turn=-1, gaze_x=-0.7, viseme="Oh"), run_time=0.6)
        self.play(SetPose(ollie, head_turn=1, gaze_x=0.7, viseme="Ee"), run_time=0.8)
        self.play(SetPose(ollie, head_turn=0, gaze_x=0, viseme="Smile",
                          brow_left=1, brow_right=1), run_time=0.6)
        self.play(SetPose(ollie, brow_left=0, brow_right=0, viseme="Neutral"), run_time=0.4)

        # talk, while one front tentacle waves
        voice = ASSETS / "hello.mp3"
        self.add_sound(str(voice))
        t0 = self.renderer.time
        line = ollie.perform(lipsync=lipsync_cached(voice),
                      motion=MotionTrack.load(ASSETS / "demo_take.json").scaled(head_tilt=0.6))
        busy.add("front_1")
        root = ollie.to_scene(np.array([*ollie.limbs["front_1"].rest_joints[0], 0.0]))
        up = root + LEFT * 1.6 + UP * 1.2
        self.play(Reach(ollie, "front_1", up, path_arc=-1.2), run_time=1.0)
        for _ in range(3):
            self.play(Reach(ollie, "front_1", up + RIGHT * 0.5 + DOWN * 0.2), run_time=0.35)
            self.play(Reach(ollie, "front_1", up), run_time=0.35)

        # a back tentacle joins in: four tentacles share that one mesh
        busy.add("back_4")
        root = ollie.to_scene(np.array([*ollie.limbs["back_4"].rest_joints[0], 0.0]))
        self.play(Reach(ollie, "back_4", root + RIGHT * 1.5 + UP * 1.1, path_arc=1.2),
                  ReleaseLimb(ollie, "front_1"), run_time=0.9)
        busy.discard("front_1")
        self.play(Reach(ollie, "back_4", root + RIGHT * 1.9 + UP * 0.4), run_time=0.4)
        self.play(Reach(ollie, "back_4", root + RIGHT * 1.5 + UP * 1.1), run_time=0.4)
        self.play(ReleaseLimb(ollie, "back_4"), run_time=0.6)
        busy.discard("back_4")
        self.wait(max(0.0, t0 + line - self.renderer.time))  # let the line finish
        ollie.stop()

        # pick up a star with one tentacle and lift it overhead
        star = Star(color=YELLOW, fill_opacity=1, stroke_width=0).scale(0.4).move_to(RIGHT * 2.2 + DOWN * 1.5)
        self.play(FadeIn(star, scale=0.5), SetPose(ollie, gaze_x=0.9, gaze_y=-0.6, head_turn=0.3))
        busy.add("front_4")
        self.play(Reach(ollie, "front_4", star, path_arc=0.6),
                  SetPose(ollie, viseme="Oh"), run_time=1.0)
        star.add_updater(lambda m: m.move_to(ollie.limb_end("front_4")))
        root = ollie.to_scene(np.array([*ollie.limbs["front_4"].rest_joints[0], 0.0]))
        top = root + RIGHT * 1.7 + UP * 1.6
        self.play(Reach(ollie, "front_4", top, path_arc=1.0),
                  SetPose(ollie, gaze_x=0.3, gaze_y=1, head_turn=0.1, viseme="Smile"), run_time=1.4)
        self.wait(0.8)
        star.clear_updaters()
        self.play(star.animate.move_to(RIGHT * 4 + UP * 2.6), ReleaseLimb(ollie, "front_4"),
                  SetPose(ollie, gaze_x=0, gaze_y=0, head_turn=0, viseme="Neutral"), run_time=1.0)
        busy.discard("front_4")
        self.wait(1.5)
