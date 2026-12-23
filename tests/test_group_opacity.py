"""Group opacity: FadeIn/FadeOut and set_opacity fade a group as one picture."""
import numpy as np
import pytest
from manim import (BLUE, DOWN, GREEN, RED, RIGHT, LEFT, UP, YELLOW, Circle, FadeIn, FadeOut,
                   Group, ImageMobject, Mobject, Scene, ShowSubmobjectsOneByOne, Square, VGroup, color_to_rgb,
                   linear, tempconfig)
from manim.scene.scene_file_writer import SceneFileWriter

from manim_puppet import group_opacity as gop

BG = np.array([0.0, 0.0, 0.0])


def frame(*mobs):
    """Draw ``mobs`` 100 px to the unit, 4 x 4 units, as RGB 0..1."""
    with tempconfig({"pixel_width": 400, "pixel_height": 400, "frame_width": 4.0,
                     "frame_height": 4.0, "background_color": "#000000"}):
        try:
            img = np.asarray(Group(*mobs).get_image().convert("RGB"))
        except NameError:                 # Manim 0.22's get_image() lacks an import
            from manim import Camera
            cam = Camera()
            cam.capture_mobjects(list(mobs))
            img = cam.pixel_array[:, :, :3]
    return img.astype(float) / 255


def px(img, x, y):
    return img[int(round(200 - y * 100)), int(round(200 + x * 100))]


def rgb(c):
    return np.array(color_to_rgb(c))


def pair():
    """A red and a blue disc that overlap around the origin."""
    return VGroup(Circle(1, color=RED, fill_opacity=1, stroke_width=0).shift(LEFT * 0.5),
                  Circle(1, color=BLUE, fill_opacity=1, stroke_width=0).shift(RIGHT * 0.5))


def test_installed():
    assert gop.is_installed()
    assert gop.install() is None          # a second install (or copy) changes nothing


def test_set_opacity_on_a_group_hides_the_overlap():
    img = frame(pair().set_opacity(0.5))
    assert np.allclose(px(img, 0, 0), px(img, 1.2, 0), atol=0.01)        # overlap == blue alone
    assert np.allclose(px(img, 1.2, 0), rgb(BLUE) * 0.5, atol=0.01)
    assert np.allclose(px(img, -1.2, 0), rgb(RED) * 0.5, atol=0.01)


def test_set_member_opacity_is_the_old_set_opacity():
    g = pair().set_member_opacity(0.5)
    assert [m.get_fill_opacity() for m in g] == [0.5, 0.5]
    img = frame(g)
    assert not np.allclose(px(img, 0, 0), px(img, 1.2, 0), atol=0.05)    # the overlap shows


def test_set_opacity_keeps_the_shapes_own_opacities():
    g = pair().set_opacity(0.3)
    assert [m.get_fill_opacity() for m in g] == [1, 1]
    assert g.get_group_opacity() == pytest.approx(0.3)


def test_single_shapes_and_family_false_are_as_before():
    c = Circle(1).set_opacity(0.5)                     # no fill: set_opacity gives it one
    assert c.get_fill_opacity() == 0.5 and c.get_group_opacity() == 1
    g = pair().set_opacity(0.4, family=False)
    assert g.get_group_opacity() == 1


def test_hidden_shapes_stay_hidden():
    hidden = Square(0.6, color=GREEN, fill_opacity=0, stroke_width=0).move_to([0, 1.4, 0])
    img = frame(VGroup(*pair(), hidden).set_opacity(0.5))
    assert np.allclose(px(img, 0, 1.4), BG, atol=0.01)


def test_nested_groups_multiply():
    inner = VGroup(pair()[1]).set_opacity(0.5)
    img = frame(VGroup(inner).set_opacity(0.5))
    assert np.allclose(px(img, 1.2, 0), rgb(BLUE) * 0.25, atol=0.01)


def test_images_fade_with_their_group():
    arr = np.zeros((20, 20, 4), np.uint8)
    arr[..., 1], arr[..., 3] = 200, 255
    im = ImageMobject(arr).set(height=1).move_to([0, -1.4, 0])
    img = frame(Group(*pair(), im).set_opacity(0.5))
    assert np.allclose(px(img, 0, -1.4), np.array([0, 200, 0]) / 255 * 0.5, atol=0.01)


def test_the_group_keeps_its_place_in_the_drawing_order():
    front = Square(0.5, color=YELLOW, fill_opacity=1, stroke_width=0)
    img = frame(pair().set_opacity(0.5), front)
    assert np.allclose(px(img, 0, 0), rgb(YELLOW), atol=0.01)


def test_a_group_at_opacity_zero_is_not_drawn():
    img = frame(pair().set_opacity(0))
    assert np.allclose(img, 0)


def test_manims_own_calls_keep_the_old_set_opacity():
    # ShowSubmobjectsOneByOne hides earlier parts with set_opacity(0), from
    # inside Manim: that stays Manim's own per-shape set_opacity.
    parts = [pair(), pair()]
    ShowSubmobjectsOneByOne(parts).update_submobject_list(2)
    assert parts[0].get_group_opacity() == 1
    assert [m.get_fill_opacity() for m in parts[0]] == [0, 0]
    assert [m.get_fill_opacity() for m in parts[1]] == [1, 1]


def test_native_puts_manim_back():
    with gop.native():
        assert not hasattr(Mobject, "set_group_opacity")
        g = pair().set_opacity(0.5)
        assert [m.get_fill_opacity() for m in g] == [0.5, 0.5]
    assert gop.is_installed() and pair().set_opacity(0.5).get_group_opacity() == 0.5


def test_copies_keep_the_group_opacity():
    assert pair().set_opacity(0.4).copy().get_group_opacity() == pytest.approx(0.4)


# ------------------------------------------------------------------ animations
def test_fade_out_changes_one_number_and_moves_nothing():
    g = pair()
    before = [m.points.copy() for m in g]
    anim = FadeOut(g, rate_func=linear)
    anim.begin()
    anim.interpolate(0.25)
    assert g.get_group_opacity() == pytest.approx(0.75)
    assert [m.get_fill_opacity() for m in g] == [1, 1]
    assert all(np.array_equal(a, m.points) for a, m in zip(before, g))
    img = frame(g)
    assert np.allclose(px(img, 0, 0), px(img, 1.2, 0), atol=0.01)


def test_fade_in_ends_at_the_groups_own_opacity():
    g = pair().set_opacity(0.6)
    anim = FadeIn(g, rate_func=linear)
    anim.begin()
    assert g.get_group_opacity() == 0
    anim.interpolate(0.5)
    assert g.get_group_opacity() == pytest.approx(0.3)
    anim.finish()
    assert g.get_group_opacity() == pytest.approx(0.6)


def test_fade_with_a_shift_moves_and_fades_the_group():
    g = pair()
    anim = FadeOut(g, shift=RIGHT * 2, rate_func=linear)
    anim.begin()
    anim.interpolate(0.5)
    assert g.get_center()[0] == pytest.approx(1.0)
    assert g.get_group_opacity() == pytest.approx(0.5)
    assert [m.get_fill_opacity() for m in g] == [1, 1]


def test_fading_several_mobjects_fades_each_one():
    a, b = pair()
    anim = FadeOut(a, b, rate_func=linear)
    anim.begin()
    anim.interpolate(0.5)
    assert a.get_group_opacity() == b.get_group_opacity() == pytest.approx(0.5)
    a, b = pair()
    anim = FadeIn(a, b, scale=0.5, rate_func=linear)
    anim.begin()
    anim.interpolate(0.5)
    assert a.get_group_opacity() == b.get_group_opacity() == pytest.approx(0.5)


def test_lag_ratio_or_group_false_fade_every_shape():
    for kw in ({"lag_ratio": 0.5}, {"group": False}):
        g = pair()
        anim = FadeOut(g, rate_func=linear, **kw)
        anim.begin()
        anim.interpolate(0.5)
        assert g.get_group_opacity() == 1
        assert min(m.get_fill_opacity() for m in g) < 1


def render(construct, **cfg):
    """Render a scene to a small video; return its frames (RGB 0..1)."""
    frames = []
    write = SceneFileWriter.write_frame

    def keep(self, pixels, *args, **kwargs):
        frames.append(np.asarray(pixels)[..., :3].astype(float) / 255)
        return write(self, pixels, *args, **kwargs)

    class S(Scene):
        def construct(self):
            construct(self)

    SceneFileWriter.write_frame = keep
    try:
        with tempconfig({"pixel_width": 160, "pixel_height": 160, "frame_width": 4.0,
                         "frame_height": 4.0, "frame_rate": 10, "background_color": "#000000",
                         "disable_caching": True, "progress_bar": "none",
                         "verbosity": "ERROR", **cfg}):
            S().render()
    finally:
        SceneFileWriter.write_frame = write
    return frames


def test_a_rendered_fade_out_shows_no_overlap(tmp_path):
    g = pair()
    frames = render(lambda s: (s.add(g), s.play(FadeOut(g), run_time=1, rate_func=linear)),
                    media_dir=str(tmp_path))
    mid = frames[len(frames) // 2]
    at = lambda img, x, y: img[int(round(80 - y * 40)), int(round(80 + x * 40))]
    assert 0.3 < at(mid, 1.2, 0)[2] / rgb(BLUE)[2] < 0.7                   # half faded
    assert np.allclose(at(mid, 0, 0), at(mid, 1.2, 0), atol=0.02)         # no overlap
    peaks = [f.max() for f in frames]
    assert all(a > b for a, b in zip(peaks, peaks[1:])) and peaks[-1] < 0.15   # fading away
    assert g.get_group_opacity() == 1                                    # and reset


def test_animate_set_opacity_on_a_group(tmp_path):
    g = pair()
    seen = []

    def construct(s):
        s.add(g)
        watch = Mobject()
        watch.add_updater(lambda m: seen.append(round(g.get_group_opacity(), 2)))
        s.add(watch)
        s.play(g.animate.set_opacity(0.2), run_time=1, rate_func=linear)

    frames = render(construct, media_dir=str(tmp_path))
    assert seen[0] == 1 and seen[-1] == pytest.approx(0.2, abs=0.05)
    assert all(a >= b for a, b in zip(seen, seen[1:]))
    assert g.get_group_opacity() == pytest.approx(0.2)
    at = lambda img, x, y: img[int(round(80 - y * 40)), int(round(80 + x * 40))]
    assert np.allclose(at(frames[-1], 0, 0), at(frames[-1], 1.2, 0), atol=0.02)
