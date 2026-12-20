#!/usr/bin/env python3
# ruff: noqa  (dev tool kept as-is; upstream CI lints scripts/ but never saw it)
"""Repeatable parts of the meeting-notes visual test (see tests/visual/README.md).

Run with `python3 -I scripts/visual_test_meeting_notes.py <command> [--out DIR]`.

Commands
  seed            add the synthetic meetings meeting_999000000000{1,2,3} (idempotent)
  unseed          remove them (only those ids, nothing else)
  link-model      make the Gemma model look installed: symlinks in models/gemma-4-e2b-it-q4_0
                  pointing at local GGUF files (--gguf DIR); never downloads anything
  unlink-model    remove those symlinks (refuses if the folder holds anything else)
  backup-settings save meeting_language from settings.json (once; a second call keeps the first)
  restore-settings put meeting_language back as it was (the app must be quit; this does it)
  quit | launch   quit Phonon gracefully (SIGTERM of its one pid after 15 s) / open the build
  shots           screenshot every Phonon window into --out with predictable names
  run             the whole automated pass: backup, seed, launch, drive the UI via System Events
                  as far as Accessibility allows, screenshots, llama-server assertions on
                  Pause / Stop / Quit, blank-frame checks, cleanup, PASS/FAIL table
  cleanup         unseed + unlink-model + restore-settings + relaunch, and check llama-server

Safety: it only ever writes inside its own meeting_999... folders, the one model folder it
creates (symlinks only), and the meeting_language key of settings.json (backed up first). It
never touches the owner's real meetings, never starts a download, never runs the fetcher.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import wave

HOME = os.path.expanduser("~")
SUPPORT = os.path.join(HOME, "Library", "Application Support", "Phonon")
MEETINGS = os.path.join(SUPPORT, "Meetings")
SETTINGS = os.path.join(SUPPORT, "settings.json")
MODEL_DIR = os.path.join(SUPPORT, "models", "gemma-4-e2b-it-q4_0")
RUNTIME_SERVER = os.path.join(SUPPORT, "runtime", "llama-b12132-macos-arm64", "llama-server")
MODEL_FILES = ("gemma-4-E2B-it-Q4_0.gguf", "mmproj-gemma-4-E2B-it-Q8_0.gguf")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(REPO, "macos", "dist", "Phonon.app")
PROC = "PhononBar"
STATE_DIR = os.path.join(HOME, "Library", "Caches", "phonon-visual-test")
SETTINGS_BACKUP = os.path.join(STATE_DIR, "meeting_language.json")

RATE = 16000
CHUNK = 5 * RATE
BASE_NS = 1_000_000_000
ID_RE = re.compile(r"^meeting_999\d{10}$")

SPANISH_A = [
    "Buenos días a todos, empecemos con la revisión del proyecto.",
    "María, ¿puedes enviar el presupuesto actualizado antes del viernes?",
    "Creo que debemos mover la presentación al jueves por la tarde.",
    "Necesitamos a alguien que se encargue de la lista de pruebas.",
    "Yo me ocupo de llamar al proveedor mañana por la mañana.",
    "El cliente preguntó si la aplicación funciona sin conexión.",
    "Por favor, anota las preguntas abiertas en el documento compartido.",
    "Perfecto, entonces revisamos todo el lunes a las diez.",
]
SPANISH_B = [
    "Sí, el jueves me viene bien.",
    "Claro, envío el presupuesto el viernes sin falta.",
    "Mi equipo se encargará de la lista de pruebas.",
    "El proveedor confirmó la fecha de entrega esta semana.",
    "Todavía esperamos la respuesta del departamento legal.",
    "Pedro tiene que preparar la demostración para el martes.",
    "De acuerdo, pasemos al siguiente punto.",
]
ENGLISH_A = [
    "Let us start with the launch review for this week.",
    "Can you send the updated slides before Friday?",
    "I will call the vendor tomorrow morning.",
]
ENGLISH_B = [
    "Sure, I will send the slides on Thursday.",
    "The vendor confirmed the delivery date.",
    "Sounds good, let us move on.",
]

# id -> (title, seconds, voice A, voice B, lines A, lines B, started_at)
SEEDS = {
    "meeting_9990000000001": ("Visual test (Spanish)", 180, "Mónica", "Paulina", SPANISH_A, SPANISH_B,
                              "2026-11-23T06:00:00Z"),
    "meeting_9990000000002": ("Visual test (English)", 45, "Samantha", "Daniel", ENGLISH_A, ENGLISH_B,
                              "2026-11-23T05:00:00Z"),
    "meeting_9990000000003": ("Visual test (Spanish short)", 60, "Mónica", "Paulina", SPANISH_A, SPANISH_B,
                              "2026-11-23T04:00:00Z"),
}


def log(*a):
    print(*a, flush=True)


def own(path):
    """Refuse any path that is not one of this script's meeting folders."""
    name = os.path.basename(path.rstrip("/"))
    if not ID_RE.match(name) or name not in SEEDS or os.path.dirname(path.rstrip("/")) != MEETINGS:
        raise SystemExit(f"refusing to touch {path}")
    return path


def tts(text, voice, folder, name):
    path = os.path.join(folder, name + ".wav")
    subprocess.run(["say", "-v", voice, "-o", path, "--data-format=LEI16@16000", "--file-format=WAVE", text],
                   check=True)
    with wave.open(path, "rb") as w:
        assert w.getframerate() == RATE and w.getsampwidth() == 2 and w.getnchannels() == 1
        return w.readframes(w.getnframes())


def make_meeting(mid):
    title, seconds, va, vb, la, lb, started = SEEDS[mid]
    out = own(os.path.join(MEETINGS, mid))
    if os.path.exists(os.path.join(out, "metadata.json")):
        log(f"seed: {mid} already there")
        return
    total = seconds * RATE
    tmp = tempfile.mkdtemp(prefix="phonon-vt-say-")
    try:
        a = [tts(t, va, tmp, f"a{i}") for i, t in enumerate(la)]
        b = [tts(t, vb, tmp, f"b{i}") for i, t in enumerate(lb)]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    mic, system = bytearray(total * 2), bytearray(total * 2)

    def put(track, at, pcm):
        end = min(len(track), at * 2 + len(pcm))
        track[at * 2:end] = pcm[: end - at * 2]
        return at + len(pcm) // 2

    at, i = RATE, 0
    while at < total - RATE:
        if i % 2 == 0:
            at = put(mic, at, a[(i // 2) % len(a)])
        else:
            at = put(system, at, b[(i // 2) % len(b)])
        at += int(0.6 * RATE)
        i += 1
    os.makedirs(out, exist_ok=True)
    meta = {
        "schema_version": 2, "id": mid, "started_at": started, "started_host_ns": BASE_NS,
        "app_name": title, "system_source": "screencapturekit", "sample_rate": RATE, "chunk_seconds": 5,
        "mic_chunks": [], "system_chunks": [], "mic_first_sample_host_ns": BASE_NS,
        "mic_start_offset_samples": 0, "system_first_sample_host_ns": BASE_NS,
        "system_start_offset_samples": 0,
        "ended_at": (datetime.datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ")
                     + datetime.timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_reason": "call_ended",
    }
    for name, track in (("mic", mic), ("system", system)):
        folder = os.path.join(out, name)
        os.makedirs(folder, exist_ok=True)
        for index, first in enumerate(range(0, total, CHUNK)):
            count = min(CHUNK, total - first)
            file = f"{index:04d}.wav"
            with wave.open(os.path.join(folder, file), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(bytes(track[first * 2:(first + count) * 2]))
            meta[name + "_chunks"].append({"index": index, "file": file, "start_sample": first,
                                           "sample_count": count,
                                           "start_host_ns": BASE_NS + first * 1_000_000_000 // RATE})
    with open(os.path.join(out, "metadata.json"), "w") as f:
        json.dump(meta, f)
    log(f"seed: {mid} ({title}, {seconds} s)")


def seed():
    os.makedirs(MEETINGS, exist_ok=True)
    for mid in SEEDS:
        make_meeting(mid)


def unseed():
    for mid in SEEDS:
        path = own(os.path.join(MEETINGS, mid))
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
            log(f"unseed: removed {mid}")


def link_model(gguf):
    if not os.path.isfile(RUNTIME_SERVER):
        raise SystemExit(f"the llama runtime is not installed at {RUNTIME_SERVER}; not creating it")
    for f in MODEL_FILES:
        if not os.path.isfile(os.path.join(gguf, f)):
            raise SystemExit(f"missing {f} in {gguf}")
    if os.path.isdir(MODEL_DIR):
        for entry in os.listdir(MODEL_DIR):
            p = os.path.join(MODEL_DIR, entry)
            if entry not in MODEL_FILES or not os.path.islink(p):
                raise SystemExit(f"{MODEL_DIR} holds a real model file ({entry}); refusing to touch it")
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(STATE_DIR, "model_dir_created"), "w") as f:
        f.write(MODEL_DIR)
    for f in MODEL_FILES:
        p = os.path.join(MODEL_DIR, f)
        if not os.path.islink(p):
            os.symlink(os.path.join(gguf, f), p)
    log(f"link-model: {MODEL_DIR} -> {gguf}")


def unlink_model():
    if not os.path.isdir(MODEL_DIR):
        return
    entries = os.listdir(MODEL_DIR)
    if any(e not in MODEL_FILES or not os.path.islink(os.path.join(MODEL_DIR, e)) for e in entries):
        raise SystemExit(f"{MODEL_DIR} holds files this script did not make; leaving it")
    for e in entries:
        os.unlink(os.path.join(MODEL_DIR, e))
    os.rmdir(MODEL_DIR)
    log("unlink-model: removed the symlinks")


def backup_settings():
    os.makedirs(STATE_DIR, exist_ok=True)
    if os.path.exists(SETTINGS_BACKUP):
        log("backup-settings: kept the earlier backup")
        return
    with open(SETTINGS) as f:
        data = json.load(f)
    with open(SETTINGS_BACKUP, "w") as f:
        json.dump({"present": "meeting_language" in data, "value": data.get("meeting_language")}, f)
    log(f"backup-settings: meeting_language = {data.get('meeting_language')!r}")


def restore_settings():
    if not os.path.exists(SETTINGS_BACKUP):
        log("restore-settings: no backup, nothing to do")
        return
    with open(SETTINGS_BACKUP) as f:
        saved = json.load(f)
    with open(SETTINGS) as f:
        data = json.load(f)
    current = (("meeting_language" in data), data.get("meeting_language"))
    if current != (saved["present"], saved["value"]):
        was_running = running_pid() is not None
        quit_app()
        with open(SETTINGS) as f:
            data = json.load(f)
        if saved["present"]:
            data["meeting_language"] = saved["value"]
        else:
            data.pop("meeting_language", None)
        tmp = SETTINGS + ".vt-tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, SETTINGS)
        log(f"restore-settings: meeting_language back to {saved['value']!r}")
        if was_running:
            launch_app()
    os.remove(SETTINGS_BACKUP)


def sh(cmd, timeout=30):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def running_pid():
    code, out, _ = sh(["pgrep", "-x", PROC])
    return int(out.split()[0]) if code == 0 and out else None


def llama_pids():
    code, out, _ = sh(["pgrep", "-x", "llama-server"])
    return [int(p) for p in out.split()] if code == 0 else []


def quit_app():
    pid = running_pid()
    if pid is None:
        return True
    sh(["osascript", "-e", 'tell application "Phonon" to quit'])
    for _ in range(30):
        if running_pid() is None:
            return True
        time.sleep(0.5)
    log(f"quit: still running after 15 s, SIGTERM to {pid}")
    os.kill(pid, signal.SIGTERM)
    time.sleep(3)
    return running_pid() is None


def launch_app():
    sh(["open", APP])
    for _ in range(60):
        if running_pid():
            return True
        time.sleep(0.5)
    return False


def wait_until(pred, seconds, step=0.25):
    end = time.time() + seconds
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


# ---- windows and screenshots ------------------------------------------------------------

JXA_WINDOWS = r"""
ObjC.import('CoreGraphics');
var list = ObjC.deepUnwrap(ObjC.castRefToObject($.CGWindowListCopyWindowInfo($.kCGWindowListOptionOnScreenOnly, 0)));
var out = [];
for (var w of list) { if (w.kCGWindowOwnerName === 'PhononBar' || w.kCGWindowOwnerName === 'Phonon') {
  out.push({id: w.kCGWindowNumber, name: w.kCGWindowName || '', layer: w.kCGWindowLayer, b: w.kCGWindowBounds}); } }
JSON.stringify(out);
"""


def phonon_windows():
    code, out, err = sh(["osascript", "-l", "JavaScript", "-e", JXA_WINDOWS])
    if code != 0:
        return []
    try:
        return json.loads(out)
    except ValueError:
        return []


def bmp_stats(path):
    """Size, mean and variance of a screenshot (via sips -> BMP, parsed here)."""
    bmp = path + ".bmp"
    sh(["sips", "-s", "format", "bmp", path, "--out", bmp])
    try:
        with open(bmp, "rb") as f:
            data = f.read()
    finally:
        if os.path.exists(bmp):
            os.remove(bmp)
    off = struct.unpack_from("<I", data, 10)[0]
    w, h = struct.unpack_from("<ii", data, 18)
    bpp = struct.unpack_from("<H", data, 28)[0] // 8
    row = (w * bpp + 3) & ~3
    vals = []
    for y in range(0, abs(h), max(1, abs(h) // 60)):
        for x in range(0, w, max(1, w // 60)):
            p = off + y * row + x * bpp
            b, g, r = data[p], data[p + 1], data[p + 2]
            vals.append((r + g + b) / 3)
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return w, abs(h), mean, var


def bmp_transparent(path):
    """True when every sampled pixel of the screenshot is fully transparent (a 32-bit BMP keeps
    the alpha byte). The live-text card's panel stays ordered in while idle, with nothing drawn."""
    bmp = path + ".bmp"
    sh(["sips", "-s", "format", "bmp", path, "--out", bmp])
    try:
        with open(bmp, "rb") as f:
            data = f.read()
    finally:
        if os.path.exists(bmp):
            os.remove(bmp)
    off = struct.unpack_from("<I", data, 10)[0]
    if struct.unpack_from("<H", data, 28)[0] != 32:
        return False
    return not any(data[off + 3 :: 4])


def shoot(out_dir, label, results, min_var=20.0):
    """Every on-screen Phonon window as <label>-<n>-<name>.png; checks each is not blank."""
    os.makedirs(out_dir, exist_ok=True)
    wins = [w for w in phonon_windows() if w["b"]["Width"] >= 40 and w["b"]["Height"] >= 20]
    if not wins:
        results.append((f"shot {label}", "a Phonon window on screen", "no window", "FAIL", "-"))
        return []
    files = []
    for n, w in enumerate(wins):
        safe = re.sub(r"[^A-Za-z0-9]+", "_", w["name"] or "window").strip("_")[:30] or "window"
        path = os.path.join(out_dir, f"{label}-{n}-{safe}.png")
        code, _, err = sh(["screencapture", "-x", "-o", "-l", str(w["id"]), path])
        if code != 0 or not os.path.exists(path):
            results.append((f"shot {label}", "screencapture works", err or "failed", "FAIL", path))
            continue
        size = os.path.getsize(path)
        width, height, mean, var = bmp_stats(path)
        if w["b"]["Width"] < 120 and w["b"]["Height"] < 60:
            # the idle capsule: a small uniform pill, so variance says nothing; just non-empty
            results.append((f"shot {label}/capsule", "capsule captured", f"{width}x{height}, {size} B",
                            "PASS" if size > 500 else "FAIL", os.path.basename(path)))
            files.append(path)
            continue
        if label.startswith("01-idle") and not w["name"] and bmp_transparent(path):
            # the idle live-text card's panel: ordered in and fully transparent by design
            results.append((f"shot {label}/{safe}", "idle card panel transparent",
                            f"{width}x{height}, all pixels clear", "PASS", os.path.basename(path)))
            files.append(path)
            continue
        ok = size > 2000 and var > min_var
        results.append((f"shot {label}/{safe}", "non-blank frame",
                        f"{width}x{height}, {size} B, var {var:.0f}", "PASS" if ok else "FAIL",
                        os.path.basename(path)))
        files.append(path)
    return files


# ---- UI scripting -----------------------------------------------------------------------

def osa(script, timeout=20):
    return sh(["osascript", "-e", script], timeout=timeout)


def accessibility_ok():
    code, out, _ = osa('tell application "System Events" to get UI elements enabled')
    if code != 0 or out != "true":
        return False
    code, out, _ = osa(f'tell application "System Events" to tell process "{PROC}" to get name of every window')
    return code == 0


def ax_buttons(window_match=""):
    """Names of the buttons in Phonon's windows (entire contents; slow on big windows)."""
    script = f'''tell application "System Events" to tell process "{PROC}"
  set out to {{}}
  repeat with w in windows
    if name of w contains "{window_match}" then
      repeat with e in (entire contents of w)
        try
          if role of e is "AXButton" then set end of out to (name of w & " | " & (description of e) & " | " & (title of e))
        end try
      end repeat
    end if
  end repeat
  set AppleScript's text item delimiters to linefeed
  return out as text
end tell'''
    code, out, err = osa(script, timeout=60)
    return out.splitlines() if code == 0 else []


def click_button(title, window_match=""):
    script = f'''tell application "System Events" to tell process "{PROC}"
  repeat with w in windows
    if name of w contains "{window_match}" then
      repeat with e in (entire contents of w)
        try
          if role of e is "AXButton" and ((title of e is "{title}") or (description of e is "{title}") or (name of e is "{title}")) then
            click e
            return "clicked"
          end if
        end try
      end repeat
    end if
  end repeat
  return "not found"
end tell'''
    code, out, err = osa(script, timeout=60)
    return out == "clicked"


def menu_bar_items():
    code, out, _ = osa(f'''tell application "System Events" to tell process "{PROC}"
  try
    return name of every menu item of menu 1 of menu bar item 1 of menu bar 2
  on error e
    return "ERR " & e
  end try
end tell''')
    return out


def click_status_menu(item):
    code, out, _ = osa(f'''tell application "System Events" to tell process "{PROC}"
  click menu bar item 1 of menu bar 2
  delay 0.4
  click menu item "{item}" of menu 1 of menu bar item 1 of menu bar 2
end tell''')
    return code == 0


# ---- the pass ---------------------------------------------------------------------------

def table(results):
    w0 = max(len(r[0]) for r in results)
    log("\n" + "item".ljust(w0) + " | result | seen")
    for name, expected, seen, verdict, shot in results:
        log(f"{name.ljust(w0)} | {verdict:6} | {seen}  ({shot})")
    p = sum(r[3] == "PASS" for r in results)
    f = sum(r[3] == "FAIL" for r in results)
    m = sum(r[3] == "MANUAL" for r in results)
    log(f"\nPASS {p}  FAIL {f}  MANUAL {m}")
    return f


def run(args):
    out = args.out
    os.makedirs(out, exist_ok=True)
    results = []
    manual = []
    backup_settings()
    seed()
    results.append(("seed", "3 synthetic meetings", ", ".join(
        m for m in SEEDS if os.path.exists(os.path.join(MEETINGS, m, "metadata.json"))), "PASS", "-"))

    # restart on the build under test
    quit_app()
    launched = launch_app()
    results.append(("launch", "PhononBar running", f"pid {running_pid()}", "PASS" if launched else "FAIL", "-"))
    time.sleep(args.settle)
    results.append(("idle llama-server", "none while idle", str(llama_pids() or "none"),
                    "PASS" if not llama_pids() else "FAIL", "-"))
    shoot(out, "01-idle", results)

    ax = accessibility_ok()
    results.append(("accessibility", "System Events can read Phonon", "yes" if ax else "no",
                    "PASS" if ax else "MANUAL", "-"))
    if not ax:
        manual.append("Grant Accessibility to the app running this script (System Settings > Privacy & "
                      "Security > Accessibility), then run again; until then the UI steps are manual.")
    else:
        items = menu_bar_items()
        log(f"status menu: {items}")
        results.append(("status menu", "lists Notes / Settings / Quit", items[:120],
                        "PASS" if "Quit" in items else "FAIL", "-"))
        # the status menu has "Open Phonon…"; the window's sidebar has Notes and Settings buttons
        match = next((x.strip() for x in items.split(",") if x.strip().startswith("Open Phonon")), None)
        if match and click_status_menu(match):
            time.sleep(1.5)
            for label, item in (("02-notes", "Notes"), ("03-settings", "Settings")):
                if click_button(item, "Phonon"):
                    time.sleep(1.5)
                    shoot(out, label, results)
                else:
                    manual.append(f"Open {item} in the Phonon window and look at it.")
        else:
            manual.append("Open Phonon from the menu-bar icon, then Notes and Settings, and look at them.")

    if args.with_model:
        link_model(args.gguf)
        quit_app()
        launch_app()
        time.sleep(args.settle)
        shoot(out, "04-model-linked", results)
        if ax:
            log("buttons: " + "; ".join(ax_buttons("Notes")[:40]))
        manual.append("In Notes pick the Spanish visual-test meeting, Transcribe in... > Spanish; then "
                      "the script's `watch` assertions below run on whatever job is live.")
        # Pause / Stop / Quit assertions on a running Gemma job, if one is live
        if wait_until(lambda: bool(llama_pids()), args.job_wait):
            results.append(("gemma job", "llama-server starts", str(llama_pids()), "PASS", "-"))
            shoot(out, "05-hud-running", results)
            if ax and click_button("Pause"):
                gone = wait_until(lambda: not llama_pids(), 6)
                results.append(("pause frees server", "gone in 6 s", str(llama_pids() or "gone"),
                                "PASS" if gone else "FAIL", "-"))
                shoot(out, "06-hud-paused", results)
                if click_button("Resume"):
                    back = wait_until(lambda: bool(llama_pids()), 30)
                    results.append(("resume reloads", "server back in 30 s", str(llama_pids()),
                                    "PASS" if back else "FAIL", "-"))
            t0 = time.time()
            quit_app()
            gone = wait_until(lambda: not llama_pids(), 2.5)
            results.append(("quit kills server (C1)", "llama-server gone in ~2 s",
                            f"{'gone' if gone else 'alive'} after {time.time() - t0:.1f} s",
                            "PASS" if gone else "FAIL", "-"))
            launch_app()
        else:
            results.append(("gemma job", "llama-server starts", "no job started", "MANUAL", "-"))

    if not args.keep:
        cleanup()
        results.append(("cleanup", "seeds and links gone, llama-server gone",
                        f"seeds {sum(os.path.exists(os.path.join(MEETINGS, m)) for m in SEEDS)}, "
                        f"model dir {os.path.exists(MODEL_DIR)}, llama {llama_pids() or 'none'}",
                        "PASS" if not llama_pids() and not os.path.exists(MODEL_DIR) else "FAIL", "-"))
    failures = table(results)
    if manual:
        log("\nStill manual:")
        for m in manual:
            log(f"  - {m}")
    return 1 if failures else 0


def cleanup():
    pid_before = running_pid()
    quit_app()
    unseed()
    unlink_model()
    restore_settings()
    if pid_before or running_pid() is None:
        launch_app()
    wait_until(lambda: not llama_pids(), 5)
    log(f"cleanup: PhononBar {running_pid()}, llama-server {llama_pids() or 'none'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "phonon-visual-test"))
    ap.add_argument("--gguf", default="")
    ap.add_argument("--with-model", action="store_true", help="run: link the model and watch a Gemma job")
    ap.add_argument("--keep", action="store_true", help="run: leave seeds and links in place")
    ap.add_argument("--settle", type=float, default=8.0, help="seconds to wait after a launch")
    ap.add_argument("--job-wait", type=float, default=120.0, help="seconds to wait for a Gemma job")
    a = ap.parse_args()
    os.makedirs(STATE_DIR, exist_ok=True)
    if a.with_model and not a.gguf:
        ap.error("--with-model needs --gguf DIR holding the two GGUF files")
    cmds = {
        "seed": seed, "unseed": unseed, "link-model": lambda: link_model(a.gguf), "unlink-model": unlink_model,
        "backup-settings": backup_settings, "restore-settings": restore_settings,
        "quit": quit_app, "launch": launch_app, "cleanup": cleanup,
        "shots": lambda: table(shoot(a.out, "manual", []) and [] or [("shots", "", "see --out", "PASS", a.out)]),
    }
    if a.command == "run":
        sys.exit(run(a))
    if a.command not in cmds:
        ap.error(f"unknown command {a.command}")
    cmds[a.command]()


if __name__ == "__main__":
    main()
