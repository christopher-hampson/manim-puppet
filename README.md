# manim-puppet

![Sam and Ollie, the example characters](https://raw.githubusercontent.com/christopher-hampson/manim-puppet/main/docs/characters.png)

Character Animator-style puppets for [Manim](https://www.manim.community/):

* **SVG puppets.** Layered artwork is rigged automatically from Character Animator layer names.
* **Automatic lip sync.** Pass an MP3, WAV or other audio file and get a viseme track. A builtin analyser is included, and [Rhubarb](https://github.com/DanielSWolf/rhubarb-lip-sync) is used if it's installed.
* **Face motion capture.** Record head position, tilt and turn, eyebrows, gaze, blinks and mouth from a webcam or video file. Takes save to JSON so you can replay them in any scene.
* **Inverse kinematics.** Move hands and feet to points and the arms and legs solve themselves. Limbs can also be pinned in place, like a *Fixed* handle in Character Animator.
* **Automatic mesh deformation.** A limb drawn as one continuous shape bends smoothly at its joints, the way Character Animator's mesh warp works. Long chains (tails, tentacles) keep their drawn curve as they bend. The output is still sharp vector art.
* **Character Animator import.** `manim-puppet import Character.puppet` converts the puppet's Illustrator artwork and recorded takes. See [below](#importing-from-adobe-character-animator).

```python
from manim import *
from manim_puppet import *

class Talk(Scene):
    def construct(self):
        sam = Puppet("sam.puppet.toml", auto_blink=True)
        self.add(sam)

        self.play(SetPose(sam, brow_left=1, brow_right=1, viseme="Smile"))

        self.add_sound("hello.mp3")
        sam.perform(lipsync=lipsync_cached("hello.mp3"),           # mouth
                    motion=MotionTrack.load("take1.json"))         # face mocap
        self.play(Reach(sam, "left_arm", UP * 2 + RIGHT * 2))      # IK, while talking
        self.wait(5)
```

`puppet.perform(...)` runs on the puppet's own clock, so other animations can play alongside it. If you want the performance as an ordinary blocking animation, use `self.play(Perform(sam, lipsync=..., motion=...))`.

## Install

```bash
uv add manim-puppet                 # core: puppets, IK, lip sync
uv add "manim-puppet[mocap]"        # + MediaPipe/OpenCV for face capture
uv add "manim-puppet[studio]"       # + the recording studio
```

or `pip install manim-puppet`. It needs Python 3.12 or newer and a working Manim install (see [Manim's installation guide](https://docs.manim.community/en/stable/installation.html)).

The example characters (Sam and Ollie), their demo scenes and the sample audio are not part of the installed package. They are in the [GitHub repository](https://github.com/christopher-hampson/manim-puppet): clone it to try them.

## Artwork conventions

Each SVG group is a layer. Groups are named by `inkscape:label`, by Illustrator's `data-name`, or by `id`. Names are matched loosely, so `Left Eyebrow`, `left_eyebrow`, `LeftEyebrow` and `Left_x20_Eyebrow` all count as the same name.

| Layer | Behaviour |
|---|---|
| `Head` | Moves, tilts and scales with head tracking. It pivots on a child handle named `…Origin`, otherwise on its bottom centre. |
| `Body` | Can lean and shift (`body_tilt`, `body_x`, `body_y`). |
| `Mouth` | Its children are visemes: `Neutral Aa D Ee F L M Oh R S Uh W-Oo Smile Surprised`. If a shape is missing, a similar one is used instead. |
| `Left/Right Eyebrow` | Raises and lowers. |
| `Left/Right Eye` | Groups the eye. Without a blink layer, the eye squashes vertically to blink. |
| `Left/Right Pupil` | Follows the gaze, staying inside `Left/Right Eyeball`. |
| `Left/Right Blink` | Shown when the eye is closed. |
| `Nose`, `Mouth`, eyes, brows | Slide sideways when the head turns (parallax). |
| `Left/Right Upper Arm`, `Forearm`, `Hand` | Arm IK chain. |
| `Left/Right Thigh`, `Shin`, `Foot` | Leg IK chain. |
| `Frontal`, `Left/Right Profile`, `Left/Right Quarter` | Head Turner views inside `Head`. `head_turn` chooses one (−1 left profile … +1 right profile). Each view can have its own mouth, eyes and brows; they all animate. |
| group with one visible child and hidden siblings | A **swap set** (e.g. a hand with `Fist`, `Point`). Switch with `puppet.set_swap("Rhand", "Fist")`. Go back with `puppet.set_swap("Rhand")`. |

**Hidden layers.** A layer marked `data-hidden="1"`, `display="none"` or `visibility="hidden"` starts hidden. Visemes, views, blinks and swaps show it when needed.

**Handles** are small shapes that mark joints. They are hidden when rendered. The recognised names are `Left/Right Shoulder, Elbow, Wrist, Hip, Knee, Ankle`, anything ending in `Origin` or `Pivot`, and anything listed under `handles` in the puppet file. If a joint has no handle, the segment's pivot is used.

Run `manim-puppet inspect your.svg` to see what was recognised. An optional `.toml` puppet file can rename layers, map visemes and add IK chains such as tails or tentacles. See [`examples/assets/ollie.puppet.toml`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/ollie.puppet.toml), which rigs eight tentacles.

## Example avatar: Sam

[`examples/assets/sam.svg`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/sam.svg) is a ready-made avatar that uses every standard layer name. Start from it, or use it to see what a rig needs:

* a head with `Frontal`, `Left Profile` and `Right Profile` views, each with eyes (eyeball, pupil, blink), eyebrows and a mouth with all 14 visemes;
* jointed arms (`Upper Arm`, `Forearm`, `Hand` with `Shoulder`/`Elbow`/`Wrist` handles), where each hand is a swap set: `Open`, `Fist`, `Point`;
* a `Jacket` that breathes and follows the head, with lapels drawn on it.

```bash
uv run manim -pql examples/sam_demo.py SamDemo
```

The artwork is generated by [`examples/assets/make_sam.py`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/make_sam.py), and [`sam.puppet.toml`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/sam.puppet.toml) sets breathing, body follow, strengths and limits.

## Example creature: Ollie

[`examples/assets/ollie.svg`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/ollie.svg) is an octopus, to show a rig that is nothing like a person:

* no neck, arms or legs: a `Mantle` dome that breathes, with the face drawn on it as the `Head` (head turns slide the features across the dome);
* eight tentacles, each one continuous shape bent as a mesh along a five-handle IK chain set up in [`ollie.puppet.toml`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/ollie.puppet.toml). The four front tentacles have a layer each. The four back ones are drawn in one shared layer, and each bends on its own;
* the same 14 visemes as Sam.

```bash
uv run manim -pql examples/ollie_demo.py OllieDemo
```

Chains of more than two bones are solved so each joint stays as close to its drawn angle as it can: a curled tip stays curled, and the bend spreads along the tentacle instead of folding into kinks. The demo also shows an idle sway that keeps every tentacle drifting without a render per tentacle. The artwork is generated by [`examples/assets/make_ollie.py`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/make_ollie.py).

## Importing from Adobe Character Animator

```bash
uv run manim-puppet import Character.puppet -o my-character
```

`import` reads the `.puppet` archive and writes:

* `Character.svg`: the Illustrator artwork, converted from the `.ai` file's native data. It keeps the layer names and nesting, hidden layers, colours, strokes, opacity and gradients.
* `Character.puppet.toml`: the puppet file to load with `Puppet(...)`.
* `<take>.motion.json`: each recorded take (`.arf`) converted to a `MotionTrack` (head position and rotation, brows, eyelids, gaze, mouth). Convert one on its own with `manim-puppet take "take 1.arf"`.

Character Animator's own names work unchanged: `+Mouth` visemes, `Head Turner` views, `Left/Right Blink`, and swap sets for trigger layers.

**Limitations**

* **Handles are inferred.** Character Animator keeps handles, tags and behaviour settings in an undocumented project database inside the archive, which is not read. Instead:
  * Arm handles (`Shoulder`, `Elbow`, `Wrist`) are inferred from the shape of each arm group. An arm group is named like `Rhand`, `Lhand`, `Left Arm` and contains an upper-arm layer, a forearm layer and a hand.
  * The handles are added to the SVG as hidden circles. If a joint is off, move its circle.
  * Leg and other custom handles are not inferred.
* **Triggers are not imported.** Keyboard triggers and their keys aren't. Use `set_swap` instead.
* **Some art is approximated.** Gradients are written to the SVG as real `<linearGradient>`/`<radialGradient>` definitions, so they look right in browsers and Illustrator. Manim paints them exactly too (see [Gradients](#gradients)). Object opacity is kept. Blend modes (Multiply and so on), clipping masks and Illustrator effects (live effects, symbols, raster images) are not converted.
* **Some take data is not used.** In takes, eye gaze and blinks are taken from the face tracker. Viseme and trigger channels are not used: run `lipsync` on the audio instead.
* **Photoshop (`.psd`) puppets are not supported.**


Mirror mode is on by default, as in Character Animator: when you move to your left, the puppet moves to screen-left. Takes can be adjusted before replaying with `MotionTrack.smoothed(0.1)`, `.scaled(head_tilt=0.5)` and `.trimmed(1, 4)`.

## Recording studio

```bash
uv sync --extra studio
manim-puppet studio examples/assets/sam.puppet.toml     # opens http://127.0.0.1:8765/
manim-puppet studio my.puppet.toml --video me.mp4        # perform from a clip and its sound
```

The studio is a local web page with a live puppet preview. It runs only on your computer: the server listens on 127.0.0.1 and nothing is uploaded. It covers the parts of Character Animator's Record workspace that get used most:

| Character Animator | Studio |
| --- | --- |
| Scene panel with the live puppet | Live preview, about 24 fps, with breathing, blinks and the head turner |
| Camera & Microphone panel | Camera image with tracking dots, Set Rest Pose (**P**), Mirror, mic level meter and the current viseme |
| Face, Eye Gaze, Blink, Lip Sync, Breathe behaviours | Properties panel: an on/off switch for each, plus strength sliders, the silence threshold, the breathing rate and the Body follow settings |
| Head Turner | Parallax and the turn at which the profile views appear |
| Dragger | Drag a hand in the preview and the arm follows with IK. It eases back to rest when you let go, or stays put with *Hold in place*; double-click a held hand to let go |
| Triggers panel | Buttons and keys (**1** to **9**, **0**, **Q**…) for every swap set. Press again to go back to the default |
| Record arming (red dots) | Choose which of Face, Eyebrows, Eye Gaze, Blink, Mouth, Lip Sync, Dragger and Triggers go into a take |
| Record button, countdown | **R** records after a 0, 3 or 5 second countdown; **Space** or **Esc** stops |
| Takes in the Timeline | Takes list: play with sound (**Space** plays the selected take), rename, delete, and **{ }** to get the Manim code for a take |

Each take goes into `takes/` next to the puppet:

* `take-N.motion.json`: face, gaze, blinks, dragged limbs and triggers;
* `take-N.wav`: the microphone recording;
* `take-N.visemes.json`: lip sync, worked out again from the whole recording, which is better than the live guess.

To use a take in a scene:

```python
sam = Puppet("sam.puppet.toml")
self.add(sam)
self.add_sound("takes/take-1.wav")
sam.perform(motion=MotionTrack.load("takes/take-1.motion.json"),
              lipsync=VisemeTrack.load("takes/take-1.visemes.json"))
self.wait(4)
```

Takes store raw tracking, so the strengths and limits are applied when the take plays back. The **{ }** code includes the studio's settings at the time you recorded. **Save settings to puppet** writes the sliders into the puppet's `.toml`, so every scene uses them.

The preview is drawn with Manim itself (with a cached-path camera), so it looks exactly like your render.

## Pose controls

You can set any `Pose` field with `puppet.set_pose(...)` or tween it with `SetPose(...)`:
`head_x head_y head_tilt head_turn head_nod head_scale body_x body_y body_tilt brow_left brow_right brow_angle_left brow_angle_right gaze_x gaze_y blink_left blink_right mouth_open smile breathe viseme`.

### Eyebrows

`brow_left`/`brow_right` raise (+1) and lower (-1) each brow. `brow_angle_left`/`brow_angle_right` tilt it: +1 raises the inner end (worried, sad) and -1 pulls it down (cross). A frown also tilts the inner ends down a little, so takes without tilt still look cross rather than just lower. The webcam records the tilt from MediaPipe's brow data.

```python
self.play(SetPose(sam, brow_left=-1, brow_right=-1))                    # cross
self.play(SetPose(sam, brow_angle_left=1, brow_angle_right=1))          # worried
self.play(SetPose(sam, brow_left=0.9, brow_right=-0.6))                 # sceptical
```

Tune them in the puppet's `[ranges]`:

* `brow` sets how far brows move up and down (head heights).
* `brow_down` sets how far they move down, as a share of `brow`. Keep it small if glasses sit just below the brows.
* `brow_angle` sets the tilt in degrees.
* `brow_link` sets how much a frown tilts the brows.

### Limiting movement

Two settings keep motion in check, so the head stays on the neck and turns don't go too far.

**Strength** scales recorded takes, like a behaviour's strength in Character Animator. It applies only to takes: poses you set by hand are not scaled. `1` means as recorded.

```python
sam.set_strength(head_turn=0.5, head_x=0.4)
```

**Limits** are hard clamps on how far each channel can move from rest. They apply to everything: poses, takes and animations. Pass `None` to remove one.

```python
sam.set_limits(head_x=0.05, head_y=0.03, head_turn=0.4)
```

* Head position is measured in head heights and angles in degrees.
* The defaults are `head_x ±0.12`, `head_y ±0.06`, `head_tilt ±25`, `body_tilt ±15`.

**In the puppet file**, use `[strength]` and `[limits]` tables. In `[ranges]`:

* `parallax` sets how far features slide when the head turns (default `0.06`).
* `view_threshold` sets the `|head_turn|` at which the head switches to a profile view (default `0.5`). Raise it to stay frontal longer.

### Breathing

This works like Character Animator's *Breathe* behaviour: the chest slowly swells and relaxes. The head and arms ride up and down with it.

```python
sam = Puppet("sam.puppet.toml", breathing=True)
sam.breathing(rate=13, depth=0.02)   # breaths per minute; 0.02 = 102% at full breath
```

* **Which layer breathes:** the first layer named `Breathe`, `Chest`, `Jacket`, `Shirt`, `Torso` or `Body`. Anything drawn entirely on top of it, such as lapels, breathes too.
* **In the puppet file:** set `[breathe] layer = "..."` and `rate = ...`. A `[breathe]` table turns breathing on by default.
* **Setting it by hand:** `breathe` is also a pose channel from 0 to 1, so `SetPose(sam, breathe=1)` is a deep breath in. Auto-breathing adds to it.

For IK there are three tools:

* `Reach(puppet, limb, point_or_mobject, path_arc=…)` moves a limb's end to a point or mobject.
* `ReleaseLimb(puppet, limb)` moves the limb back to rest.
* `puppet.pin(limb, point)` and `puppet.release(limb)` set and clear a pin instantly.

You can move puppets with normal Manim calls (`shift`, `scale`, `rotate`, `.animate`). Rigging keeps working after the move.

### Body follow

By default the torso stands still while the head moves. A `[body]` table makes the jacket feel worn rather than rigid:

```toml
[body]
follow = 0.45        # shoulders follow this share of the head's movement
follow_tilt = 0.35   # ...and of its tilt
follow_turn = 0.4    # shoulders shift a little as the head turns
lag = 0.14           # seconds the torso trails the head (springy, settles by itself)
shoulder_lift = 0.07 # jacket shoulder rises as an arm is raised (head heights)
```

The chest layers (the breathing layers) bend from the hips instead of moving as one piece, so the hem stays on the hips and the legs stay planted. Arms ride the shoulders, and raised arms lift the shoulder they hang from. You can also set these with `puppet.set_body(...)`, or with the *Body* sliders in the studio.

## Development

```bash
uv sync --all-extras && uv run pytest
uv run manim -pql examples/sam_demo.py SamDemo        # the example avatar
uv run manim -pql examples/ollie_demo.py OllieDemo    # tentacles: mesh deformation
python examples/assets/make_sam.py                    # rebuild sam.svg
python examples/assets/make_ollie.py                  # rebuild ollie.svg
```

## Licence

MIT: see [LICENSE](https://github.com/christopher-hampson/manim-puppet/blob/main/LICENSE). This covers the code and the example assets (Sam, Ollie and the demo audio and take).
