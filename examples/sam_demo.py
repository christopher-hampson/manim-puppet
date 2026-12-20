"""Demo: Sam, the example avatar.

Render with::

    uv run manim -pql examples/sam_demo.py SamDemo
"""
from pathlib import Path

from manim import *

from manim_puppet import MotionTrack, Puppet, Reach, ReleaseLimb, SetPose, lipsync_cached

ASSETS = Path(__file__).parent / "assets"


class SamDemo(Scene):
    def construct(self):
        self.camera.background_color = "#dde3ea"
        sam = Puppet(ASSETS / "sam.puppet.toml", auto_blink=True).shift(LEFT * 2.5)
        self.add(sam)

        # head turner views and expressions
        self.play(SetPose(sam, head_turn=-1, viseme="Oh", gaze_x=-0.6), run_time=0.6)
        self.wait(0.3)
        self.play(SetPose(sam, head_turn=1, viseme="Ee", gaze_x=0.6), run_time=0.6)
        self.wait(0.3)
        self.play(SetPose(sam, head_turn=0, viseme="Neutral", gaze_x=0,
                          brow_left=1, brow_right=1), run_time=0.6)
        self.play(SetPose(sam, brow_left=0, brow_right=0), run_time=0.4)

        # talk: lip sync from audio, plus a recorded face take
        voice = ASSETS / "hello.mp3"
        self.add_sound(str(voice))
        sam.perform(lipsync=lipsync_cached(voice), motion=MotionTrack.load(ASSETS / "demo_take.json"))

        # ...while waving (IK) with the open hand
        shoulder = sam.to_scene(sam.handle_position("Right Shoulder"))
        up = shoulder + LEFT * 1.5 + UP * 1.0
        self.play(Reach(sam, "right_arm", up, path_arc=-1), run_time=1.0)
        for _ in range(3):
            self.play(Reach(sam, "right_arm", up + RIGHT * 0.45), run_time=0.35)
            self.play(Reach(sam, "right_arm", up), run_time=0.35)
        self.play(ReleaseLimb(sam, "right_arm"), run_time=0.8)

        # a fist pump on the other side
        sam.set_swap("Left Hand", "Fist")
        fist = sam.to_scene(sam.handle_position("Left Shoulder")) + RIGHT * 1.4 + UP * 0.8
        self.play(Reach(sam, "left_arm", fist), run_time=0.6)
        self.play(Reach(sam, "left_arm", fist + DOWN * 0.4), run_time=0.25)
        self.play(Reach(sam, "left_arm", fist), run_time=0.25)
        self.play(ReleaseLimb(sam, "left_arm"), run_time=0.6)
        sam.set_swap("Left Hand")
        sam.stop()

        # point at something: the arm aims, the finger follows the forearm
        star = Star(color=YELLOW, fill_opacity=1).scale(0.5).move_to(RIGHT * 4 + UP * 2)
        self.play(FadeIn(star, scale=0.5))
        sam.set_swap("Left Hand", "Point")
        shoulder = sam.to_scene(sam.handle_position("Left Shoulder"))
        d = (star.get_center() - shoulder) / np.linalg.norm(star.get_center() - shoulder)
        self.play(Reach(sam, "left_arm", shoulder + 1.9 * d, path_arc=0.4),
                  SetPose(sam, gaze_x=0.8, gaze_y=0.5, head_turn=0.2, viseme="Smile"), run_time=0.8)
        self.wait(0.6)
        self.play(SetPose(sam, gaze_x=0, gaze_y=0, head_turn=0), run_time=0.4)
        self.wait(0.6)
        self.play(ReleaseLimb(sam, "left_arm"), SetPose(sam, viseme="Neutral"), run_time=0.8)
        sam.set_swap("Left Hand")
        self.wait(0.5)
