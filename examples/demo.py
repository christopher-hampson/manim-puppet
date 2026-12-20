"""Demo: lip sync + replayed face mocap + IK, all at once.

    uv run manim -pql examples/demo.py Demo
"""
from pathlib import Path

from manim import *

from manim_puppet import MotionTrack, Puppet, Reach, ReleaseLimb, SetPose, lipsync_cached

ASSETS = Path(__file__).parent / "assets"


class Demo(Scene):
    def construct(self):
        blob = Puppet(ASSETS / "blob.svg", height=6.5, auto_blink=True).to_edge(LEFT, buff=1.5)
        self.add(blob)

        # 1. expressions by hand
        self.play(SetPose(blob, brow_left=1, brow_right=1, gaze_x=1, viseme="Smile"))
        self.play(SetPose(blob, head_tilt=-10, head_turn=0.8, gaze_x=0.6, gaze_y=0.6))
        self.play(SetPose(blob, head_tilt=0, head_turn=0, gaze_x=0, gaze_y=0,
                          brow_left=0, brow_right=0, viseme="Neutral"))

        # 2. talk: automatic lip sync + a recorded face take, in the background
        voice = ASSETS / "hello.mp3"
        visemes = lipsync_cached(voice)
        take = MotionTrack.load(ASSETS / "demo_take.json").scaled(head_x=0.15, head_tilt=0.6)
        self.add_sound(str(voice))
        blob.perform(lipsync=visemes, motion=take, loop=False)

        # 3. ...while waving with IK (targets are scene points; the arm solves itself)
        shoulder = blob.to_scene(blob.handle_position("Left Shoulder"))
        up = shoulder + RIGHT * 0.8 + UP * 1.0
        ball = Dot(up + RIGHT * 0.25, radius=0.12, color=YELLOW)
        self.play(FadeIn(ball), Reach(blob, "left_arm", up, path_arc=-1), run_time=1.2)
        for _ in range(3):
            self.play(Reach(blob, "left_arm", up + LEFT * 0.5), run_time=0.35)
            self.play(Reach(blob, "left_arm", up), run_time=0.35)
        self.play(ReleaseLimb(blob, "left_arm"), FadeOut(ball))
        # kick
        foot = blob.limb_end("left_leg")
        self.play(Reach(blob, "left_leg", foot + RIGHT * 1.0 + UP * 0.6), run_time=0.5)
        self.play(ReleaseLimb(blob, "left_leg"), run_time=0.5)
        self.wait(4)  # performance keeps playing in the background
        self.play(blob.animate.shift(RIGHT * 2).scale(0.7))
        self.wait(1)
