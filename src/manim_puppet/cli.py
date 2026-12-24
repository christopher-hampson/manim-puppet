"""``manim-puppet`` command line.

    manim-puppet inspect Character.pupp
    manim-puppet check Character.pupp            # what is missing, misnamed or misplaced
    manim-puppet lipsync voice.mp3 -o voice.visemes.json
    manim-puppet record -o take1.json            # webcam 0
    manim-puppet record --video me.mp4 -o take1.json
    manim-puppet record --arms -o wave.motion.json   # face and arms
    manim-puppet record --arms-only -o arms.motion.json  # a second pass: just the arms
    manim-puppet layer face.motion.json arms.motion.json -o both.motion.json
    manim-puppet import Character.puppet                 # from Character Animator -> Character.pupp/
    manim-puppet pack Character.pupp                     # folder -> dist/Character.pupp (one file)
    manim-puppet unpack Downloads/Character.pupp         # one file -> ./Character.pupp/ (folder)
    manim-puppet take "take 1.arf" -o take1.json         # a Character Animator take
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _inspect(args):
    from .puppet import Puppet

    print(Puppet(args.puppet).describe())


def _check(args):
    from .check import check

    report = check(args.puppet)
    print(report.to_json() if args.json else report)
    if report.errors or (args.strict and report.warnings):
        raise SystemExit(1)


def _lipsync(args):
    from .lipsync import lipsync

    track = lipsync(args.audio, engine=args.engine,
                    **({"dialog": open(args.dialog).read()} if args.dialog else {}))
    out = args.output or args.audio + ".visemes.json"
    track.save(out)
    print(f"{track} ({track.meta.get('engine')}) -> {out}")
    if args.print:
        for t, v in track.keys:
            print(f"{t:8.3f}  {v}")


def _record(args):
    from .mocap import record

    source = args.video if args.video else args.camera
    track = record(source, args.output, preview=not args.no_preview, mirror=not args.no_mirror,
                   calibrate=args.calibrate, duration=args.duration, smooth=args.smooth,
                   arms=args.arms or args.arms_only, face=not args.arms_only)
    print(f"{track} -> {args.output}")


def _layer(args):
    from .tracks import MotionTrack

    try:
        track = MotionTrack.layered(*(MotionTrack.load(t) for t in args.takes), replace=args.replace)
    except ValueError as exc:
        raise SystemExit(f"manim-puppet: {exc} (or use --replace)")
    track.meta["layers"] = [Path(t).name for t in args.takes]
    out = Path(args.output)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"manim-puppet: {out} exists; choose another name or pass --overwrite")
    track.save(out)
    print(f"{track} -> {out}")


def _import(args):
    from .ch_import import import_puppet
    from .check import check

    out = Path(args.output or Path(args.puppet).stem)
    if out.suffix.lower() != ".pupp":
        out = out.with_name(out.name + ".pupp")
    summary = import_puppet(args.puppet, out, height=args.height, takes=not args.no_takes)
    print(f"bundle   -> {out}/")
    for t in summary["takes"]:
        print(f"take     -> {out / t}")
    for skipped in summary.get("skipped", []):
        print(f"skipped  take {skipped}")
    for side, joints in summary["handles"].items():
        print(f"inferred {side.lower()} arm handles: {', '.join(joints)}")
    if args.outline:
        print("\n".join(summary["outline"]))
    print()
    print(check(out))           # what was recognised, and what to fix


def _pack(args):
    from .bundle import pack

    out = pack(args.folder, args.output)
    print(f"{args.folder} -> {out} ({out.stat().st_size / 1024:.0f} KB)")


def _unpack(args):
    from .bundle import unpack

    out = unpack(args.file, args.output, overwrite=args.overwrite)
    print(f"{args.file} -> {out}/")


def _take(args):
    from .ch_take import take_to_motion

    track = take_to_motion(args.take, fps=args.fps, mirror=args.mirror)
    out = args.output or str(Path(args.take).with_suffix(".motion.json"))
    track.save(out)
    print(f"{track} -> {out}")


def _studio(args):
    from .studio import Studio, serve

    camera = None if args.no_camera else (args.video or args.camera)
    body = args.body_video or args.body_camera
    studio = Studio(args.puppet, camera=camera, microphone=not args.no_mic,
                    takes=args.takes, size=args.size, body_camera=body)
    studio.start()
    try:
        serve(studio, port=args.port, open_browser=not args.no_browser)
    finally:
        studio.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="manim-puppet", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect", help="show what the puppet rig recognised in the artwork")
    p.add_argument("puppet", help=".pupp bundle (or an .svg / .toml puppet)")
    p.set_defaults(fn=_inspect)

    p = sub.add_parser("check", help="check the rig: missing, misnamed or misplaced layers and handles")
    p.add_argument("puppet", help=".pupp bundle (or an .svg / .toml puppet)")
    p.add_argument("--strict", action="store_true", help="exit with an error on warnings too")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.set_defaults(fn=_check)

    p = sub.add_parser("lipsync", help="analyse an audio file into visemes")
    p.add_argument("audio")
    p.add_argument("-o", "--output")
    p.add_argument("--engine", choices=["auto", "builtin", "rhubarb"], default="auto")
    p.add_argument("--dialog", help="transcript text file (rhubarb only)")
    p.add_argument("--print", action="store_true", help="print the keys")
    p.set_defaults(fn=_lipsync)

    p = sub.add_parser("record", help="record face (and arm) motion capture to a take file")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", help="track a video file instead of the webcam")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--calibrate", type=float, default=1.0, help="neutral-face seconds")
    p.add_argument("--duration", type=float, help="stop after N recorded seconds")
    p.add_argument("--smooth", type=float, default=0.06, help="smoothing window, seconds")
    p.add_argument("--arms", action="store_true", help="also track the arms (MediaPipe Pose)")
    p.add_argument("--arms-only", action="store_true",
                   help="track only the arms, to layer over a face take (see: layer)")
    p.set_defaults(fn=_record)

    p = sub.add_parser("layer", help="combine takes recorded separately (say face, then arms) into one")
    p.add_argument("takes", nargs="+", help="motion takes (.motion.json), bottom layer first")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--replace", action="store_true",
                   help="where takes share a channel, let the later take win (default: refuse)")
    p.add_argument("--overwrite", action="store_true", help="replace the output file if it exists")
    p.set_defaults(fn=_layer)

    p = sub.add_parser("import", help="convert an Adobe Character Animator .puppet")
    p.add_argument("puppet", help=".puppet file")
    p.add_argument("-o", "--output", help="output bundle folder (default: <name>.pupp)")
    p.add_argument("--height", type=float, default=7.0, help="puppet height in scene units")
    p.add_argument("--no-takes", action="store_true", help="don't convert recorded takes")
    p.add_argument("--outline", action="store_true", help="print the layer outline")
    p.set_defaults(fn=_import)

    p = sub.add_parser("pack", help="zip a .pupp bundle folder into a single .pupp file")
    p.add_argument("folder", help=".pupp bundle folder")
    p.add_argument("-o", "--output", help="output file (default: dist/<name>.pupp)")
    p.set_defaults(fn=_pack)

    p = sub.add_parser("unpack", help="unzip a single .pupp file into a bundle folder")
    p.add_argument("file", help=".pupp file")
    p.add_argument("-o", "--output", help="output folder (default: <name>.pupp in the current folder)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing bundle folder")
    p.set_defaults(fn=_unpack)

    p = sub.add_parser("take", help="convert a Character Animator take (.arf) to a motion track")
    p.add_argument("take")
    p.add_argument("-o", "--output")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--mirror", action="store_true", help="swap screen left and right")
    p.set_defaults(fn=_take)

    p = sub.add_parser("studio", help="open the recording studio (live puppet preview in a browser)")
    p.add_argument("puppet", help=".pupp bundle folder (or an .svg / .toml puppet)")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--video", help="use a video file (and its sound) instead of webcam and mic")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--body-camera", type=int,
                   help="a second webcam for arm tracking, while the first tracks the face")
    p.add_argument("--body-video", help="a video file for arm tracking (with --video for the face)")
    p.add_argument("--no-mic", action="store_true")
    p.add_argument("--takes", help="folder for takes (default: the bundle's takes/ folder)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--size", type=int, default=720, help="preview size in pixels")
    p.add_argument("--no-browser", action="store_true", help="don't open a browser")
    p.set_defaults(fn=_studio)

    args = ap.parse_args(argv)
    from .bundle import BundleError

    try:
        args.fn(args)
    except BundleError as exc:
        ap.exit(1, f"manim-puppet: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
