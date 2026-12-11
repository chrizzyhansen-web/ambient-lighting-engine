# Ambient Lighting Engine

> [!WARNING]
> Epilepsy warning: This app controls animated LED lights with changing colors,
> flicker, and brightness changes. These effects may affect people with
> photosensitive epilepsy or light sensitivity. If so, do not use the lighting
> effects. Disabling neon flicker does not stop all animation.
> The app shows this warning when opened. You can choose **Never show this warning
> again** to save that choice in your current browser.

quick setup summary for non-nerds, all you really need to do is download spicetify,
(https://spicetify.app/#install) get a groq api, (https://console.groq.com/keys) apply
for a govee api on your phone (Profile > Settings > Apply for Api) then let the auto setup
thing handle the rest of it.

Turns a Govee RGBIC LED strip into a Spotify-synced visualizer. A background
loop polls your currently playing track every few seconds. On the first play
of a song, it sends the album art and track metadata to Groq once and saves a
continuous keyframe plan locally. Replays reuse that plan and interpolate its
colors locally without another AI request. The app
pushes the resulting color/brightness back to your lights — building up during intros,
peaking during choruses, fading during outros, and winding down to warm
amber/blue tones if you set a sleep timer.

If you already have Spicetify installed and your API keys ready, setup is
pretty straightforward: just run the app, follow the built-in wizard, and fill
in the Spotify, Groq, and Govee details. No `.env` file to hand-edit — a local
web setup wizard handles all your keys.

## License

This project is licensed under the [MIT License](LICENSE).

You may use, copy, modify, and run this software on your own device for personal or experimental use. You may not submit unsolicited code changes to this repository without explicit approval from the project owner. Suggestions, feature requests, and bug reports are welcome through GitHub Issues or Discussions.

## Reading "now playing" — two options

**Spicetify (default, recommended)** — a free extension that runs inside your
existing Spotify desktop app and pushes now-playing data to this app locally.
Works with a completely free Spotify account, no OAuth, no Premium. See the
in-app Help page (or `app/spicetify-extension/ambientLightingBridge.js`) for the
one-time install.

**Spotify Web API** — the original approach, using OAuth and Spotify's cloud
API. As of Spotify's Feb 2026 Developer Mode policy change, this now requires
the app-owning account to have Spotify Premium. Pick this in Setup only if
you have Premium and prefer the cloud API over Spicetify.

## Install & Run (Windows, no command line)

1. Install [Python 3](https://www.python.org/downloads/) once and select
   **"Add python.exe to PATH"** during setup.
2. Download the repository and double-click **`Ambient Lighting Engine.bat`**.
   It downloads the latest GitHub version, updates the app files, installs or
   updates the Python packages, and starts the app. Use the same file whenever
   you want to launch it; it checks for updates each time.
3. The app and its extension file live in
   `%LOCALAPPDATA%\AmbientLightingEngine\program`. Settings and saved song plans
   live separately in `%LOCALAPPDATA%\AmbientLightingEngine\data`, so updates
   keep them. The first launch also brings over `config.json` and song plans
   from the folder containing the launcher, if present.
4. For Spicetify, install Spicetify once, then use **Install extension
   automatically** in the setup page. You do not need to find or copy the
   extension file yourself.

The launcher compares `VERSION.txt` before replacing installed files. GitHub
must contain a higher version for an update to apply; bump this version when
publishing a new release. Older or unversioned GitHub contents are skipped so
they cannot replace a newer local install.

### Want a real standalone `.exe` instead?

Once steps 1–2 above are done, you can turn this into a single `.exe` file
that runs without Python installed at all:

```
py -3 -m pip install pyinstaller
py -3 -m pyinstaller --onefile --add-data "app/templates;app/templates" --add-data "app/spicetify-extension;app/spicetify-extension" --name "AmbientLightingEngine" app/webapp.py
```

This must be run once on a Windows machine (can't be cross-built from
Mac/Linux). The finished `.exe` will be in the `dist` folder — copy it
anywhere and double-click it like any other app. First run will still ask
Windows Defender/SmartScreen to confirm you trust it, since it's unsigned.

## Install & Run (Mac/Linux)

```bash
pip install -r requirements.txt --break-system-packages
python app/webapp.py
```

Open **http://127.0.0.1:5000** — it'll route you to the setup wizard on first
run.

## Setup wizard

1. **Spotify** — choose Spicetify for the free desktop bridge, or paste your
   Client ID/Secret from
   [developer.spotify.com/dashboard](https://developer.spotify.com/dashboard).
   Add `http://127.0.0.1:5000/spotify/callback` as a Redirect URI in your
   Spotify app settings, save your keys, then click **Connect Spotify** —
   it handles the OAuth login and stores your refresh token automatically.
2. **Groq** — paste an API key from
   [console.groq.com/keys](https://console.groq.com/keys). Groq analyzes track
   metadata and album art and returns a full-song keyframe plan. The song audio stays
   local and never goes to Groq. Plans are saved in compressed `song_lighting_cache.json.gz` and
   reused when the same Spotify track plays again. Cover art is analyzed locally
   into four dominant colors; Groq receives those color codes and song metadata,
   never the image or audio.
3. **Govee** — paste your API key (used only for a read-only capabilities
   lookup) and enter the device model/SKU (e.g. `H619B`). Click **Detect Device**
   to search your local network and fill in the MAC-style Device ID. Enable
   **LAN Control** in Govee Home and keep the light and computer on the same network.

Settings and cached song plans are saved under `data/` (gitignored — never
commit these files, because settings contain live credentials).

## Dashboard

Once configured, the dashboard shows a live color preview synced to what
your lights are currently doing, the track playing, and Start/Stop controls.
You can set:
- **Maximum brightness** — a saved, adjustable device-brightness ceiling,
  defaulting to 5%.
- **Neon segment flicker** — subtle, brief variation on a small local group of
  segments; bursts stay under two seconds, happen about every 20–34 seconds,
  and can be disabled in the dashboard.
- **Saved song plans** — review cached plans and delete one to make Groq
  generate it again the next time that track plays.
- **Poll interval** — how often the loop checks Spotify. This does not cause
  extra Groq calls; each track's keyframe plan is generated once and sampled locally.
- **Live song response** — the local listener estimates BPM from Spotify audio
  attacks and times color swells to the beat. Very fast songs use half-time to
  keep movement comfortable. Choose **Smooth and gentle** in Lighting controls
  to use the slower response from the previous version. Track color changes
  keep their slower white sweep. Calm passages retain visible motion, while
  intense movement stays capped. It captures Spotify app audio only, keeps
  samples in memory, and never uploads audio or makes extra Groq calls. Other
  desktop sounds cannot affect it.
- **Sleep timer** — minutes until lights force ultra-low-intensity warm
  tones and eventually shut off entirely, overriding song energy.

## Govee connection behavior

The app discovers the configured light on your local network and sends
control commands directly over UDP when LAN Control is enabled. It never
falls back to cloud control. A read-only startup request checks device
capabilities and learns the RGBIC segment count. Govee LAN packets do not receive acknowledgements,
so a light that silently ignores a packet cannot be detected automatically.

When the device reports independently addressable zones and LAN control is
available, the engine renders a gentle water-like palette drift at up to 30 FPS and
sweeps a white transition wave across the zones on song changes or large color
shifts. Brief flicker bursts stay under two seconds and happen about every 20–34
seconds. Rare shadow waves can dim some segments without lighting the entire strip.
The app preloads the next
queued track's plan while the current song plays when Spotify exposes that
queue item. Other lights use whole-device color. The local audio listener can
be unavailable if its audio packages/device are missing; in that case the
cached song plan continues to drive the lights without extra AI usage.

## Credits and references

- The layered, ocean-like motion is an original adaptation inspired by
  [Pacifica by Mark Kriegsman and Mary Corey March](https://github.com/FastLED/FastLED/blob/master/examples/Pacifica/Pacifica.ino)
  in the FastLED project. This app uses its own Oklab renderer and song-specific
  palettes rather than copying the sketch.
- The LAN frame timing and Razer/DreamView protocol were cross-checked against
  [LedFx](https://github.com/LedFx/LedFx) and the MIT-licensed
  [Govee Razer LED Controller](https://github.com/bochelork/govee_razer_led).
  No source code from those projects was copied for the frame-pacing change.

## Project structure

```
Ambient Lighting Engine.bat  Downloads updates and launches the app
app/                         Application code, templates, and Spotify extension
data/                        Local settings and song-plan cache; never commit
tools/                       Optional LAN, audio, and AI diagnostics
tests/                       Audio and engine verification scripts
requirements.txt             Python packages used by the app
VERSION.txt                  Release version checked by the updater
```

The top level now has the launcher and project information. Runtime code is
inside `app/`; optional diagnostics and verification scripts are grouped into
`tools/` and `tests/`. Double-click `tools/Test LAN.bat` only when you need to
diagnose local Govee connectivity.

`app/audio_listener.py` captures Spotify's Windows app audio locally for the active
playback/lighting loop. The AI plan still infers the palette and long-song arc
from Spotify metadata and album art. The listener adjusts energy and motion
locally as the song plays; audio stays in memory and is not saved, uploaded, or
transcribed. If Spotify cannot be found, audio response reports an error and
the cached song plan continues to drive the lights.
