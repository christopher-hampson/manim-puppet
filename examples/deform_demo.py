"""Mesh deformation demo: limbs drawn as single shapes bend like Character Animator meshes.

    uv run manim -pql examples/deform_demo.py Noodle
"""
from pathlib import Path

from manim import *

from manim_puppet import Puppet, Reach, ReleaseLimb, SetPose, lipsync_cached

ASSETS = Path(__file__).parent / "assets"


class Noodle(Scene):
    def construct(self):
        noodle = Puppet(ASSETS / "noodle.svg", height=6.5, auto_blink=True)
        self.add(noodle)

        def at(handle, dx, dy):
            return noodle.to_scene(noodle.handle_position(handle)) + RIGHT * dx + UP * dy

        voice = ASSETS / "hello.mp3"
        self.add_sound(str(voice))
        noodle.perform(lipsync=lipsync_cached(voice))

        # wave with the arm that has its own layer
        up = at("Left Shoulder", 0.9, 1.3)
        self.play(Reach(noodle, "left_arm", up, path_arc=-1.2), run_time=1)
        for _ in range(3):
            self.play(Reach(noodle, "left_arm", up + LEFT * 0.7 + DOWN * 0.1), run_time=0.3)
            self.play(Reach(noodle, "left_arm", up), run_time=0.3)

        # the other arm is drawn into the torso: it bends through the body mesh
        self.play(Reach(noodle, "right_arm", at("Right Shoulder", -1.3, 0.6), path_arc=1),
                  ReleaseLimb(noodle, "left_arm"), run_time=1)
        self.play(Reach(noodle, "right_arm", at("Right Shoulder", 0.9, -0.6)), run_time=0.8)
        self.play(ReleaseLimb(noodle, "right_arm"), run_time=0.6)

        # rubber-hose kick, and the body still tilts as a whole
        self.play(Reach(noodle, "left_leg", at("Left Hip", 1.1, -0.5)),
                  SetPose(noodle, body_tilt=6), run_time=0.6)
        self.play(ReleaseLimb(noodle, "left_leg"), SetPose(noodle, body_tilt=0), run_time=0.6)
        self.play(noodle.animate.scale(0.6).shift(RIGHT * 3))
        self.play(Reach(noodle, "right_arm", noodle.get_center() + LEFT * 1.5 + UP * 0.8), run_time=0.8)
        self.wait(1.5)
