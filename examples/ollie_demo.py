"""Demo: Ollie the octopus. A puppet with eight mesh-deformed tentacles and no arms or legs.

The tentacles dangle (``[dangle]`` in ollie.pupp/puppet.toml): they drift in
the current and trail behind when Ollie swims. A tentacle that reaches for
something is driven by IK, and drifts again once it lets go.

Render with::

    uv run manim -pql examples/ollie_demo.py OllieDemo
"""
from pathlib import Path

import numpy as np
from manim import *

from manim_puppet import Puppet, Reach, ReleaseLimb, SetPose, lipsync_cached

ASSETS = Path(__file__).parent / "assets"
class OllieDemo(Scene):
    def construct(self):
        self.camera.background_color = "#d9ecf2"
        ollie = Puppet(ASSETS / "ollie.pupp", auto_blink=True).shift(LEFT * 2.2)
        self.add(ollie)
        self.wait(1)

        # swim up and settle: the tentacles trail, then drift back
        self.play(SetPose(ollie, body_y=0.5, body_x=0.15), run_time=0.7)
        self.play(SetPose(ollie, body_y=0, body_x=0), run_time=0.9)
        self.wait(0.6)

        # expressions: the face slides across the dome when the head turns
        self.play(SetPose(ollie, head_turn=-1, gaze_x=-0.7, viseme="Oh"), run_time=0.6)
        self.play(SetPose(ollie, head_turn=1, gaze_x=0.7, viseme="Ee"), run_time=0.8)
        self.play(SetPose(ollie, head_turn=0, gaze_x=0, viseme="Smile",
                          brow_left=1, brow_right=1), run_time=0.6)
        self.play(SetPose(ollie, brow_left=0, brow_right=0, viseme="Neutral"), run_time=0.4)

        # talk, while one front tentacle waves
        voice = ollie.audio("hello")
        self.add_sound(str(voice))
        t0 = self.renderer.time
        line = ollie.perform(lipsync=lipsync_cached(voice),
                      motion=ollie.take("hello").scaled(head_tilt=0.6))
        root = ollie.to_scene(np.array([*ollie.limbs["front_1"].rest_joints[0], 0.0]))
        up = root + LEFT * 1.6 + UP * 1.2
        self.play(Reach(ollie, "front_1", up, path_arc=-1.2), run_time=1.0)
        for _ in range(3):
            self.play(Reach(ollie, "front_1", up + RIGHT * 0.5 + DOWN * 0.2), run_time=0.35)
            self.play(Reach(ollie, "front_1", up), run_time=0.35)

        # a back tentacle joins in: four tentacles share that one mesh
        root = ollie.to_scene(np.array([*ollie.limbs["back_4"].rest_joints[0], 0.0]))
        self.play(Reach(ollie, "back_4", root + RIGHT * 1.5 + UP * 1.1, path_arc=1.2),
                  ReleaseLimb(ollie, "front_1"), run_time=0.9)
        self.play(Reach(ollie, "back_4", root + RIGHT * 1.9 + UP * 0.4), run_time=0.4)
        self.play(Reach(ollie, "back_4", root + RIGHT * 1.5 + UP * 1.1), run_time=0.4)
        self.play(ReleaseLimb(ollie, "back_4"), run_time=0.6)
        self.wait(max(0.0, t0 + line - self.renderer.time))  # let the line finish
        ollie.stop()

        # pick up a star with one tentacle and lift it overhead
        star = Star(color=YELLOW, fill_opacity=1, stroke_width=0).scale(0.4).move_to(RIGHT * 2.2 + DOWN * 1.5)
        self.play(FadeIn(star, scale=0.5), SetPose(ollie, gaze_x=0.9, gaze_y=-0.6, head_turn=0.3))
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
        self.wait(1.5)
