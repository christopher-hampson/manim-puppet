# manim-puppet

[![Tests](https://github.com/christopher-hampson/manim-puppet/actions/workflows/tests.yml/badge.svg)](https://github.com/christopher-hampson/manim-puppet/actions/workflows/tests.yml)

![Sam and Ollie, the example characters](https://raw.githubusercontent.com/christopher-hampson/manim-puppet/main/docs/characters.png)

Character Animator-style puppets for [Manim](https://www.manim.community/):

* **SVG puppets.** Layered artwork is rigged automatically from Character Animator layer names.
* **Automatic lip sync.** Pass an MP3, WAV or other audio file and get a viseme track. A builtin analyser is included, and [Rhubarb](https://github.com/DanielSWolf/rhubarb-lip-sync) is used if it's installed.
* **Face motion capture.** Record head position, tilt and turn, eyebrows, gaze, blinks and mouth from a webcam or video file. Takes save to JSON so you can replay them in any scene.
* **Arm tracking.** Your arms drive the puppet's arms through IK, using [MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker). The elbow bends the way yours does. See [Arm tracking](#arm-tracking).
* **Inverse kinematics.** Move hands and feet to points and the arms and legs solve themselves. Limbs can also be pinned in place, like a *Fixed* handle in Character Animator.
* **Idle motion.** The small, restless movement of real capture (head drift, eye saccades, brow twitches), so a keyframed puppet never looks frozen. See [Idle motion](#idle-motion).
* **Automatic mesh deformation.** A limb drawn as one continuous shape bends smoothly at its joints, the way Character Animator's mesh warp works. Long chains (tails, tentacles) keep their drawn curve as they bend. The output is still sharp vector art.
* **Character Animator import.** `manim-puppet import Character.puppet` converts the puppet's Illustrator artwork and recorded takes. See [below](#importing-from-adobe-character-animator).

```python
from manim import *
from manim_puppet import *

class Talk(Scene):
    def construct(self):
        sam = Puppet("Sam.pupp", auto_blink=True)               # a puppet bundle
        self.add(sam)

        self.play(SetPose(sam, brow_left=1, brow_right=1, viseme="Smile"))

        voice = sam.audio("hello")                                 # Sam.pupp/audio/hello.mp3
        self.add_sound(str(voice))
        sam.perform(lipsync=lipsync_cached(voice),                 # mouth
                    motion=sam.take("hello"))                      # face mocap take
        self.play(Reach(sam, "left_arm", UP * 2 + RIGHT * 2))      # IK, while talking
        self.wait(5)
```

`puppet.perform(...)` runs on the puppet's own clock, so other animations can play alongside it. If you want the performance as an ordinary blocking animation, use `self.play(Perform(sam, lipsync=..., motion=...))`. Both play a take the same way: with the puppet's strengths and limits, tracked arms, dragged limbs and triggers. `Perform` plays on top of a running `perform()` (say, background lip sync), and when it ends the puppet goes back to its own pose.

## Install

```bash
uv add manim-puppet                 # core: puppets, IK, lip sync
uv add "manim-puppet[mocap]"        # + MediaPipe/OpenCV for face and arm capture
uv add "manim-puppet[studio]"       # + the recording studio
```

or `pip install manim-puppet`. It needs Python 3.12 or newer and a working Manim install (see [Manim's installation guide](https://docs.manim.community/en/stable/installation.html)).

The example characters (Sam and Ollie), their demo scenes and the sample audio are not part of the installed package. They are in the [GitHub repository](https://github.com/christopher-hampson/manim-puppet): clone it to try them.

## Puppet bundles (`.pupp`)

A character lives in one **bundle**: a folder named `Name.pupp`, or the same contents zipped into a single file named `Name.pupp`. `Puppet(...)` opens either.

```
Sam.pupp/
├── puppet.toml      rig settings (required)
├── artwork.svg      the layered artwork (required)
├── takes/           recorded takes: <take>.motion.json, plus the studio's <take>.wav and <take>.visemes.json
├── audio/           sound files, with their <file>.visemes.json lip-sync caches
└── source/          originals kept for reference, e.g. Character Animator's .ai and .arf (never loaded)
```

```python
sam = Puppet("Sam.pupp")
sam.takes                  # {"hello": Path(".../takes/hello.motion.json"), ...}
sam.take("hello")          # a MotionTrack
sam.audio("hello")         # Path to audio/hello.mp3 (the extension is optional)
```

Work in the folder form: every file is text or a normal media file, so git shows what changed. To hand the character to someone, pack it into one file:

```bash
manim-puppet pack Sam.pupp                   # folder -> dist/Sam.pupp (a zip)
manim-puppet unpack Downloads/Sam.pupp       # zip -> ./Sam.pupp/ (a folder)
```

`pack` leaves out clutter such as `.DS_Store` and `__pycache__`. `unpack` refuses paths that would escape the folder, and never overwrites an existing folder unless you pass `--overwrite`. A zipped bundle can be used directly: it is unpacked into a cache (`~/.cache/manim-puppet`) the first time. To change it, unpack it.

`puppet.toml` starts with `format = 1`. A newer manim-puppet that changes the layout will raise the number, and older versions will say so instead of misreading the bundle.

Older puppets still load: a plain `.svg`, or a `.toml` file whose `svg = "..."` line points at the artwork.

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

**Handles** are small shapes that mark joints. They are hidden when rendered. The recognised names are `Left/Right Shoulder, Elbow, Wrist, Hip, Knee, Ankle`, anything ending in `Origin` or `Pivot`, and anything listed under `handles` in `puppet.toml`. If a joint has no handle, the segment's pivot is used. The studio's [rigging editor](#recording-studio) can move handles and add new ones.

### Gradients

Linear and radial SVG gradients (`<linearGradient>`, `<radialGradient>`) are painted exactly as browsers and Illustrator draw them, with every stop, the focal point and `gradientTransform`. Manim on its own draws such fills as black. A gradient moves, turns, scales and bends with its shape as the puppet moves, and fades with it.

This works with Manim 0.22 and with the next Manim, which colours shapes with *paints*. On the next Manim, a radial gradient is drawn as a colour field, a small image of the gradient laid over its shape. Manim draws colour fields only under a flat camera, so a puppet with radial gradients can't be fixed in the frame or shown in a `ThreeDScene` there.

To give Manim's own `SVGMobject` the same gradients, call `manim_puppet.enable_svg_gradients()`.

Run `manim-puppet inspect Name.pupp` to see what was recognised. The bundle's `puppet.toml` can rename layers, map visemes and add IK chains such as tails or tentacles. See [`ollie.pupp/puppet.toml`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/ollie.pupp/puppet.toml), which rigs eight tentacles.

### Checking a rig

A puppet loads even when parts of its rig are missing or misnamed; the parts
just don't move. `manim-puppet check` lists what it finds, each with a hint:

```
$ manim-puppet check Name.pupp
Checking Name.pupp
  found: parts Head, Body, Mouth, ...; mouth shapes 12; head views 3; limbs left_arm, right_arm
  warning puppet.toml [deform]: unknown setting 'resolutoin' (did you mean 'resolution'?)
  warning eyebrows: found Left Eyebrow but no Right Eyebrow
      hint: name the layer "Right Eyebrow", or map it: [layers] right_eyebrow = "..."
  warning left_arm: no Left Elbow handle: the joints are guessed from the layers' shapes
      hint: add small shapes named 'Left Elbow' at the joints, or place them in the studio's rigging editor
0 errors, 3 warnings, 0 notes
```

* **Errors**: the puppet won't load, or a setting it refuses (a misspelt pose
  channel in `[limits]`, a word where a number goes), or a take that can't be read.
* **Warnings**: likely mistakes: settings nothing reads, a feature on one side
  only, limbs without handles, handles outside their layer, missing mouth shapes
  (with what lip sync shows instead), names in `puppet.toml` the artwork lacks.
* **Notes**: fine if intended, such as no eyebrows at all, or no Smile mouth.

It exits with an error code when there are errors, so you can use it in CI
(`--strict` fails on warnings too). `--json` prints the report as JSON, and
`manim_puppet.check.check(path)` returns it in Python. The studio's rigging
editor shows the same report under the layers, and updates it as you edit.

## Example avatar: Sam

[`examples/assets/sam.pupp`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/sam.pupp) is a ready-made avatar that uses every standard layer name. Start from it, or use it to see what a rig needs:

* a head with `Frontal`, `Left Profile` and `Right Profile` views, each with eyes (eyeball, pupil, blink), eyebrows and a mouth with all 14 visemes;
* jointed arms (`Upper Arm`, `Forearm`, `Hand` with `Shoulder`/`Elbow`/`Wrist` handles), where each hand is a swap set: `Open`, `Fist`, `Point`;
* a `Jacket` that breathes and follows the head, with lapels drawn on it.

```bash
uv run manim -pql examples/sam_demo.py SamDemo
```

Its `artwork.svg` is generated by [`examples/assets/make_sam.py`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/make_sam.py), and [`puppet.toml`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/sam.pupp/puppet.toml) sets breathing, body follow, strengths and limits. The bundle also holds a sample take and line of audio (`sam.take("hello")`, `sam.audio("hello")`).

## Example creature: Ollie

[`examples/assets/ollie.pupp`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/ollie.pupp) is an octopus, to show a rig that is nothing like a person:

* no neck, arms or legs: a `Mantle` dome that breathes, with the face drawn on it as the `Head` (head turns slide the features across the dome);
* eight tentacles, each one continuous shape bent as a mesh along a five-handle IK chain set up in [`puppet.toml`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/ollie.pupp/puppet.toml). The four front tentacles have a layer each. The four back ones are drawn in one shared layer, and each bends on its own;
* the same 14 visemes as Sam.

```bash
uv run manim -pql examples/ollie_demo.py OllieDemo
```

Chains of more than two bones are solved so each joint stays as close to its drawn angle as it can: a curled tip stays curled, and the bend spreads along the tentacle instead of folding into kinks. The tentacles also [dangle](#dangle): they drift in the current and trail behind when Ollie swims. Its `artwork.svg` is generated by [`examples/assets/make_ollie.py`](https://github.com/christopher-hampson/manim-puppet/blob/main/examples/assets/make_ollie.py).

## Importing from Adobe Character Animator

```bash
uv run manim-puppet import Character.puppet          # -> Character.pupp/
```

`import` reads the `.puppet` archive and writes a bundle folder, `Character.pupp` (choose another name with `-o`):

* `artwork.svg`: the Illustrator artwork, converted from the `.ai` file's native data. It keeps the layer names and nesting, hidden layers, colours, strokes, opacity and gradients.
* `puppet.toml`: the rig settings, to tune by hand or from the studio.
* `takes/<take>.motion.json`: each recorded take (`.arf`) converted to a `MotionTrack` (head position and rotation, brows, eyelids, gaze, mouth). Convert one on its own with `manim-puppet take "take 1.arf"`.
* `audio/`: any sound files in the archive.
* `source/`: the original `.ai` and `.arf` files, kept for reference.

After converting, `import` prints the [rig check](#checking-a-rig) of the new bundle: what it recognised and what to fix.

In the [studio](#recording-studio), **Import .puppet…** in the top bar does the same: pick a `.puppet`, and the studio converts it next to the open puppet, shows the rig check and switches to the new puppet (its takes become the take library).

Illustrator files from CS6 onward are read, and duplicated layer names such as `Ah 2` or `Oh copy` still count as mouth shapes.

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
manim-puppet studio examples/assets/sam.pupp            # opens http://127.0.0.1:8765/
manim-puppet studio My.pupp --video me.mp4               # perform from a clip and its sound
manim-puppet studio My.pupp --body-camera 1              # a second webcam for the arms
```

The studio is a local web page with a live puppet preview. It runs only on your computer: the server listens on 127.0.0.1 and nothing is uploaded. It covers the parts of Character Animator's Record workspace that get used most:

| Character Animator | Studio |
| --- | --- |
| Scene panel with the live puppet | Live preview, about 24 fps, with breathing, blinks and the head turner |
| Camera & Microphone panel | Camera image with tracking dots, Set Rest Pose (**P**), Mirror, mic level meter and the current viseme |
| Face, Eye Gaze, Blink, Lip Sync, Breathe behaviours | Properties panel: an on/off switch for each (Arms, for body tracking, starts off), plus strength sliders, the silence threshold, the breathing rate and the Body follow settings |
| Head Turner | Parallax and the turn at which the profile views appear |
| Dragger | Drag a hand in the preview and the arm follows with IK. It eases back to rest when you let go, or stays put with *Hold in place*; double-click a held hand to let go |
| Triggers panel | Buttons and keys (**1** to **9**, **0**, **Q**…) for every swap set. Press again to go back to the default |
| Record arming (red dots) | Choose which of Face, Eyebrows, Eye Gaze, Blink, Mouth, Arms, Lip Sync, Dragger and Triggers go into a take |
| Record button, countdown | **R** records after a 0, 3 or 5 second countdown; **Space** or **Esc** stops |
| Takes in the Timeline | Takes list: play with sound (**Space** plays the selected take), rename, delete, and **{ }** to get the Manim code for a take |
| Recording one behaviour at a time | **Over**: record a new layer over an existing take (see [Layered takes](#layered-takes)) |
| Timeline editing of a take | **✎**: trim, cut, scale, smooth, flatten or redraw channels (see *Editing takes*, below) |
| Rig workspace | **Rig**: move and add handles, build limbs, make them dangle (see *Rigging*, below) |
| Edit › Undo / Redo | **Undo** and **Redo** (**Ctrl+Z**, **Ctrl+Shift+Z** or **Ctrl+Y**) |

Each take goes into the bundle's `takes/` folder (the studio needs the folder form of a bundle, since it saves into it):

* `take-N.motion.json`: face, gaze, blinks, tracked arms, dragged limbs and triggers;
* `take-N.wav`: the microphone recording;
* `take-N.visemes.json`: lip sync, worked out again from the whole recording, which is better than the live guess.

To use a take in a scene:

```python
sam = Puppet("Sam.pupp")
self.add(sam)
self.add_sound(str(sam.bundle / "takes" / "take-1.wav"))
sam.perform(motion=sam.take("take-1"),
            lipsync=VisemeTrack.load(sam.bundle / "takes" / "take-1.visemes.json"))
self.wait(4)
```

**Editing takes.** Click **✎** on a take to open it on a timeline, with its sound, lip sync and a curve for each channel. Click the timeline to scrub (the puppet holds that frame), drag to select a part, and **Space** plays from the playhead.

* **Trim to selection** and **Cut** change the take's length. The motion, lip sync and sound are cut together, so they stay in step.
* Tick channels on the left to hand-tune them, in the selection or across the whole take:
  * **Scale ×** exaggerates movement (above 1) or tones it down (below 1), measured from rest;
  * **Smooth** takes out jitter;
  * **Rest** holds the channel at rest, to flatten a bad moment;
  * **Offset** shifts it up or down;
  * **✎ Draw** lets you draw a new curve for the highlighted channel;
  * **Delete channels** removes them from the take.
* Edits ease in and out over 0.15 s at the edges of the selection, so the puppet never jumps.
* Tick **Save as copy** to write the result as a new take and keep the original. Otherwise the take changes in place, and **Undo** puts it back.

The same edits work from Python, through `manim_puppet.studio.editing`.

**Rigging.** Click **Rig** to set up the puppet without editing files. The puppet holds its rest pose, with its handles drawn as dots and its limbs as lines.

* **Drag a handle** to move a joint, such as an elbow that sits in the wrong place.
* **＋ Handle** adds a handle the artwork doesn't have. Pick its layer in the layer list, then click where it goes.
* **＋ Limb** builds a new chain, such as a tail, ears or a scarf. Click its handles in order, from the root to the tip. Then either click the layers that make up its segments, or pick none so that the layer bends as one mesh.
* Click a limb and tick **dangles** to give it physics, with sliders for gravity, stiffness, damping, wind and the rest of the [Dangle](#dangle) settings.

Every change is written to the bundle's `puppet.toml`, and the puppet reloads straight away. A change that would break the rig is refused, and **Undo** reverses any change. Handle positions are stored in `[rig.handles]` as fractions of the artwork's size, so they survive a different scene height:

```toml
[rig.handles]
"Left Elbow" = [0.82, 0.55]                       # moved
"Lapel Tip" = { at = [0.5, 0.62], layer = "Lapel" } # added

[limbs.lapel]
segments = ["Lapel"]
joints = ["Neck Origin"]
effector = "Lapel Tip"

[dangle.lapel]
gravity = 6
```

**Undo and redo.** Recording, editing, rigging, deleting and renaming takes, every setting and **Save settings to puppet** can be undone, and redone, for as long as the studio runs. A slider drag counts as one step. Nothing is deleted straight away: a deleted take moves into the session's undo folder (`~/.cache/manim-puppet/studio/<session>/`), and undo moves it back. These folders are kept for a week, then cleared when a studio starts.

Takes store raw tracking, so the strengths and limits are applied when the take plays back. The **{ }** code includes the studio's settings at the time you recorded. **Save settings to puppet** writes the sliders into the bundle's `puppet.toml`, so every scene uses them.

The preview is drawn by Manim's own Cairo renderer, so it looks exactly like your render. It keeps one renderer for the whole session and draws only the shapes that can be seen, so shapes that didn't move since the last frame cost almost nothing.

## Arm tracking

Arm tracking uses Google's [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) (Apache-2.0), which ships in the `mocap` extra. Its model (about 9 MB) downloads on first use to `~/.cache/manim-puppet`. It runs on the CPU and only on your computer.

```bash
manim-puppet record --arms -o wave.motion.json               # webcam: face and arms
manim-puppet record --arms --video me.mp4 -o wave.motion.json
```

In the studio, switch on **Arms (body tracking)** in the Properties panel. The camera image shows the tracked arms in blue.

How it works:

* Each arm is recorded relative to its shoulder and divided by your arm length, so `1` means fully stretched however far you are from the camera. Your arm length is the longest one seen so far; press **C** (or **Set Rest Pose** in the studio) after stepping back or forward.
* The channels are `arm.screen_left.*` and `arm.screen_right.*`: `x`, `y` for the wrist, `ex`, `ey` for the elbow (y up) and `on` (1 while the arm is in view). They name a side of the screen rather than a puppet's limb, so one take can drive any puppet.
* The puppet's `left_arm` and `right_arm` get the screen sides they're drawn on. The wrist goes to the same place relative to the shoulder, scaled to the puppet's arm, and the IK solve bends the elbow to the side yours bends.
* With mirroring (the default), it works like a mirror: raise the arm on your left and the arm on the left of the screen rises.
* When an arm leaves the frame it eases back to rest. Pins and dragged limbs win over tracking.
* A take records even when the face is too small to track (a full-body shot), with the face held neutral.

Playback works like any other take. Use the `arms` strength to tone it down; `0` keeps the arms at rest:

```python
sam.set_strength(arms=0.7)
sam.perform(motion=MotionTrack.load("wave.motion.json"))
```

For live use, pass channel values (from `mocap.ArmSolver`) straight to `sam.track_arms(values)`, and `sam.track_arms(None)` to let go.

## Layered takes

You don't have to perform everything at once. Record the face in one pass and the arms in another (or with two cameras at once), and nothing from one pass overwrites the other.

**In the studio**, pick a take under **Over** next to the Record button, arm only what you want to add (say just **Arms**), and record. The take plays while you perform, without the channels you're recording. Its sound plays too, unless you're recording new lip sync; use headphones if the microphone is on. The result is saved as a new take that holds both passes, and the take you recorded over is left exactly as it was. The takes list shows what each take was recorded over.

**Two cameras at once**: `--body-camera 1` (or `--body-video arms.mp4`) tracks the arms on a second camera while the first one tracks the face, for example one close up and one further back that sees your whole upper body. Both go into the same take.

**From the command line**, record each pass to its own file and layer them:

```bash
manim-puppet record -o face.motion.json                    # face only
manim-puppet record --arms-only -o arms.motion.json        # then just the arms
manim-puppet layer face.motion.json arms.motion.json -o both.motion.json
```

**In a scene**, pass a list of takes, or add a take to one that's already playing:

```python
sam.perform(motion=[sam.take("face"), sam.take("arms")])   # played together
sam.perform(motion=sam.take("face"))
self.wait(2)
sam.perform(motion=sam.take("wave"), layer=True)           # the face carries on
```

If two takes record the same channel, layering stops with an error naming the channels instead of letting one win. Drop them from one take with `take.without("head_x", "arm.")`, keep only some with `take.only(...)`, or pass `replace=True` (`--replace`) to let the later take win. After a shorter take ends, its values hold, except that tracked and dragged arms ease back to rest. `MotionTrack.layered(*takes, starts=[...])` also lets each take start at its own time.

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

**In `puppet.toml`**, use `[strength]` and `[limits]` tables. In `[ranges]`:

* `parallax` sets how far features slide when the head turns (default `0.06`).
* `view_threshold` sets the `|head_turn|` at which the head switches to a profile view (default `0.5`). Raise it to stay frontal longer.

### Dangle

Parts that hang (hair, earrings, a tail, Ollie's tentacles) can swing with physics, like Character Animator's Dangle behaviour. They trail behind when the puppet moves, sway in the wind, and settle back to the shape you drew. Add a `[dangle.<name>]` table to `puppet.toml`:

```toml
[dangle.tail]          # an existing limb: its joints swing
gravity = 4

[dangle.earring]       # or a new chain, set up like [limbs]
segments = ["Left Earring"]   # hangs from its Origin handle (or its centre)
stiffness = 30
wind = 0.5
```

| Setting | Default | What it does |
| --- | --- | --- |
| `stiffness` | 60 | How strongly it springs back to the drawn shape; higher is stiffer |
| `root_stiffness` | 3 | How many times stiffer it is at the root than at the tip |
| `damping` | 3 | How quickly swinging dies away (0 swings for ever) |
| `gravity` | 4 | Downward pull, in head heights per second² (0 floats, like underwater) |
| `wind` | 0 | Sideways push (negative blows to screen-left) |
| `gusts` | 0.5 | How much the wind comes and goes |
| `max_bend` | 60 | The most (degrees) a joint can bend away from its drawn angle, so it can't fold up |
| `enabled` | true | Turn it off without removing it |

In a scene, `puppet.dangle("tail", wind=1.5)` changes the settings (or makes any limb dangle), and `puppet.settle()` puts every dangle back at rest. A dangling limb you pin, drag or `Reach` with is driven by IK while held, and swings on from there when you let go. Physics runs on the puppet's own clock, so renders come out the same every time.

### Idle motion

Motion capture is never perfectly still: the head drifts and settles, the eyes hop between points, and the brows twitch. A keyframed puppet has none of this, so it can look frozen between moves. Idle motion adds it back:

```python
sam = Puppet("Sam.pupp", idle=True)            # or idle={"amount": 0.7}
sam.idle(amount=1.2, speed=0.8)                # change it (and switch it on)
sam.idle(False)                                # ease it out; sam.idle() eases it back in
```

| Setting | Default | What it does |
| --- | --- | --- |
| `amount` | 1.0 | Overall size. 1 looks like a person sitting still in front of a webcam; 0 is none |
| `speed` | 1.0 | How fast it wanders. 2 is twice as restless |
| `tremor` | 0 | A quicker wobble (1 to 2.5 Hz) on top, as a share of the slow drift. Try 0.2 for a nervous character |
| `gaze` | 0.06 | How far the eyes hop between fixations (0 keeps the eyes still) |
| `fixation` | 2.2 | Average seconds the eyes rest before hopping |
| `seed` | 0 | A different seed gives a different, repeatable performance |

It moves the head (position, tilt, turn, nod), the brows (mostly together, as real brows do), the eyes and a little of the body. It is added on top of the pose, so `SetPose`, `Reach` and lip sync work as usual. Any channel a playing take drives is left alone, since real capture already moves. The movement depends only on the puppet's clock, so a scene renders the same every time. Switching it on or off eases over 0.6 seconds. To make it the default for a puppet, add an `[idle]` table (empty for the defaults) to its `puppet.toml`:

```toml
[idle]
amount = 0.8
```

### Breathing

This works like Character Animator's *Breathe* behaviour: the chest slowly swells and relaxes. The head and arms ride up and down with it.

```python
sam = Puppet("Sam.pupp", breathing=True)
sam.breathing(rate=13, depth=0.02)   # breaths per minute; 0.02 = 102% at full breath
```

* **Which layer breathes:** the first layer named `Breathe`, `Chest`, `Jacket`, `Shirt`, `Torso` or `Body`. Anything drawn entirely on top of it, such as lapels, breathes too.
* **In `puppet.toml`:** set `[breathe] layer = "..."` and `rate = ...`. A `[breathe]` table turns breathing on by default.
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

**The head stays on the neck.** The neck is often drawn as part of the body, beside the head layer rather than inside it. These things keep the two joined without stretching the neck:

* `body_x`, `body_y` and `body_tilt` move the head with the body, even when the head layer isn't inside the body layer.
* The head rides the shoulders as they lean. A tilt leans the chest from the hips, which swings the shoulders sideways; the head goes with them, as the arms do, instead of leaving the neck to cover the difference.
* The neck bends to meet the head. The part of the neck that tucks up behind the head moves with the head, and the part above the collar blends from the body to the head. Collars and shirts around it keep their shape. `neck` sets how tall the bending part is, in head heights (the default is 0.08; 0 turns it off):

```toml
[body]
neck = 0.08
neck_stretch = 0.05
```

* `neck_stretch` limits how far the head gets from where the shoulders hold it, in head heights (the default is 0.05; 0 turns the limit off). This is the part of the head's move the body doesn't follow, plus the body's lag. Small moves are untouched; past half the limit the head eases off towards it, so the neck never stretches far.

## Fading a puppet

Manim's `FadeOut` and `set_opacity` make every shape transparent on its own,
so a fading puppet shows its insides: the neck through the chin, the shirt
through the sleeves, and the hidden mouths, hands and handles. Importing
`manim_puppet` patches Manim so that a group fades as one picture, like a
layer's opacity in a drawing program:

* `FadeIn` and `FadeOut` fade what they are given as one picture (with or
  without `shift`, `scale` or `target_position`);
* `set_opacity` on anything with submobjects (a puppet, a `VGroup`, `Text`,
  `MathTex`) sets the opacity of the whole group, and animates with
  `.animate.set_opacity(...)`.

```python
self.play(FadeOut(puppet))
self.play(puppet.animate.set_opacity(0.4))
```

It is also faster for a puppet: a plain fade changes one number a frame
instead of the colour of a thousand shapes (about half the render time).

What stays as before: `set_opacity` on a single shape or with
`family=False`, Manim's own internal calls, fades with a `lag_ratio`, and the
OpenGL renderer. `mob.set_member_opacity(x)` is the old `set_opacity` and
`FadeOut(mob, group=False)` the old fade. Opacities of nested groups multiply,
as layers in layers do. Set `MANIM_GROUP_OPACITY=0` before the import to
leave Manim unpatched. The patch lives in `manim_puppet.group_opacity` and
works with the Cairo renderer of Manim 0.22 and of the Manim after it.

## Development

```bash
uv sync --all-extras && uv run pytest
uv run manim -pql examples/sam_demo.py SamDemo        # the example avatar
uv run manim -pql examples/ollie_demo.py OllieDemo    # tentacles: mesh deformation
python examples/assets/make_sam.py                    # rebuild sam.pupp/artwork.svg
python examples/assets/make_ollie.py                  # rebuild ollie.pupp/artwork.svg
```

Every push to `main` and every pull request runs the tests on Python 3.12, 3.13 and 3.14, and renders both examples ([`tests.yml`](.github/workflows/tests.yml)). Publishing a release runs the tests again before uploading to PyPI ([`release.yml`](.github/workflows/release.yml)).

## Licence

MIT: see [LICENSE](https://github.com/christopher-hampson/manim-puppet/blob/main/LICENSE). This covers the code and the example assets (Sam, Ollie and the demo audio and take).
