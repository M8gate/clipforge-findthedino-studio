# ClipForge Studio

A desktop editing suite for vertical video (YouTube Shorts, TikTok, Instagram Reels), built on ClipForge's
agent crew. Paste links, and the agents find the moments and edit each one into a Short. Every Short they make
is a real multi-track timeline, so you can keep editing it by hand, or tell the Copilot what to change.

It is a native Windows app (Qt). No browser, no server.

```
paste links → download → transcript → Director → Scout ⇄ Critic → Editor ──→ a timeline per Short
                                                                              │
        Coach ← your approve / reject + your hand edits ← you edit ←─ Judge ←─┘──→ export
            └──────────── Trainer: playbook learned from Shorts you feed it ───────────┘
```

## Start it

Double-click **`Start ClipForge Studio.bat`**. The first time it runs `setup.ps1`, which creates a private
Python environment in `.venv` and installs the packages (and ffmpeg and Deno with winget if they're missing).

Everything you make stays on this PC, in the `data` folder next to the app.

## First-time setup (2 minutes)

Open **Settings**.

1. **Pick a model.** Out of the box every agent uses the **Mock** model: it needs nothing and lets you click
   through the whole app, but its picks are crude. For real edits:
   - **Already use ClipForge?** Click **Import from ClipForge…** to copy your API keys and model profiles.
   - **Cloud:** paste a key under *API keys* (Anthropic, OpenAI, OpenRouter or Gemini). Claude profiles are built in.
   - **Local and free:** start LM Studio or Ollama with a model loaded, then **Add local model…**.
   - Then choose **Use one model for every agent**, or set them one by one.
   - Models that can **see images** make the Scout (on videos with little talking), the Editor (deciding which
     stretches with no talking to keep), the Judge and the Shorts Analyst much better.
2. **Optional:** in **Styles → Fonts… → Free font pack**, click **Get all**. Several built-in styles are
   designed around those fonts (they fall back to fonts already on your PC until then).
3. **Optional:** *Settings → Face tracker → Get it* so Auto-reframe follows faces, and *Body tracker → Get it*
   so it can also follow someone whose face isn't in view.

## The eight tabs

### Create
Paste video links (one per line) or add local files, choose how many Shorts, how long, which style (or let the
agents pick) and which platform, then **Create**. Each link becomes a project. You can list specific
scenes you want ("the story about the airport", "around 12:30"). When a project finishes, double-click it to open
it in the editor.

- **Make: separate Shorts, or one story edit.** A story edit takes the best moments and weaves them into one
  piece: the Showrunner orders them, writes a title and chapter cards, picks the transitions, one style and one
  music bed.
- **Every edit is planned, not decorated.** The Editor first lays out the beats (hook, setup, build, payoff,
  button; you'll see them as markers on the timeline), then ties each cut, effect, sound and line of text to a
  beat. It can open with a **cold open** (the strongest few seconds first, as a teaser), choose how the edit
  **ends** (clean cut, freeze-frame, fade), and score it with **your own sounds and music**. A tidy-up pass then
  lands every sound on its word or cut and thins out anything piled up.
- **Stopped? Resume.** Everything finished is saved as it goes: the download, the transcript, and each agent's
  work. If a job stops (you clicked Stop, the model server went away, the app was closed), the project shows
  ⏸ with the step it stopped at. Select it and click **Resume**: it carries on from that step instead of
  starting over. From the editor, **Make Shorts…** offers the same.

### Generate
Make a video from scratch: no source footage. Describe it, and the **Producer** agent drafts a script and shot
list. A narrator reads the script, each shot is generated, and the result is built as an ordinary timeline that
opens in **Edit**.

- **Design chat (left).** Talk to the Producer to change anything ("punchier hook", "make shot 3 a close-up",
  "more cinematic"). It always reads the current plan, including what you typed into it yourself, and returns the
  whole plan with only what you asked for changed. Its model is chosen in *Settings → Producer*; a model that can
  see images reads your references directly.
- **References (left, below).** Add photos or screenshots (**Add…**, drop files on the page, or **Paste** /
  Ctrl+Shift+V for a screenshot). Say what to take from each one, and whether it guides the look, shows a subject,
  or is the exact first frame of a shot. Tick a reference on a shot to use it there.
- **Script and shots (middle).** Every shot has the line the narrator reads and the prompt the video model gets.
  Edit either directly. **Look** is added to every shot's prompt so the shots match each other. **Hear** plays a
  line, **Re-shoot** makes a new take, **Takes** switches between takes, the arrows reorder.
- **Narrator (right).** Four kinds of voice, and whichever you pick the words are timed so captions land on them:
  - *Windows voice*: free, instant, robotic.
  - *Piper voice*: free, runs on this PC, clear ready-made voices (one `.onnx` file each).
  - *F5-TTS voice*: free, runs on this PC's graphics card, the most natural. It speaks in the voice of a short
    sample: use the sample voice that ships with F5, or **Add voice…** to make one from 5 to 12 seconds of
    someone speaking (the app writes down the words in the sample; correct them, the match matters). Use voices
    you have the right to use. The model loads once per run (up to a minute), then each line takes a few seconds.
  - *Higgsfield voice*: studio quality, uses your Higgsfield credits.

  Piper and F5-TTS are not installed into the app: it finds them where they already live (a `.venv` with `piper`
  or `f5_tts` in a project under your Documents folder, and Piper voice files in a `models/piper` folder) and
  runs them there. If that project moves, the voices disappear from the list until it is found again.
- **Shots: storyboard draft or Higgsfield.** *Storyboard draft* makes each shot a moving card for free, in
  seconds, so you can hear and watch the whole video (narration, captions, timing, music) before spending
  anything. Switch to *Higgsfield* and press the button again to generate the real shots: the narration is kept.
- **Only what changed is redone.** Change one line and only that line is re-recorded; change one prompt and only
  that shot is re-generated. A stopped or failed run carries on from where it stopped. If a shot fails (for
  example the service refuses a prompt), a storyboard card stands in for it so the cut is still whole.
- **Before you make it** lists what would make the video come out wrong: a shot with no visual, narration longer
  than one generated clip can cover, a slow opening line, a script far off the length you asked for.

**Connecting Higgsfield.** On the Generate tab choose *Higgsfield* and click **Connect Higgsfield**. Your browser
opens on Higgsfield's own sign-in page; approve ClipForge Studio there and the app is connected. It uses
Higgsfield's connector for AI apps (MCP), which works on every plan including trials, and bills the same account
and credits as the Higgsfield skill. The app never sees your password: it keeps only the sign-in token Higgsfield
hands back, in `data/higgsfield/`. Before generating, the app asks Higgsfield what the shots will cost and shows
the estimate next to your balance; nothing is generated until you say yes. (If the app is not signed in this way
but Higgsfield's command-line tool is installed and signed in, the app uses that instead. Higgsfield does not
allow the command-line tool to generate on a trial plan.)

### Edit
A full non-linear editor:

- **Timeline:** unlimited video, text, effect and audio tracks. Drag to move, drag an edge to trim, razor to
  cut, ripple delete, snapping, markers, copy/paste, multi-select, undo/redo for everything.
- **Monitor:** real-time preview with sound. Click anything on the picture to select it; drag to move it, drag
  a corner to resize. Safe-zone overlays show where each app's buttons cover your video.
- **Inspector:** position, scale, rotation, opacity, crop, flip, blend modes, speed, fades, transitions, a
  colour grade (11 sliders, 10 looks, `.cube` LUTs), an effect stack (blur, sharpen, vignette, grain, glow,
  pixelate, RGB split, mirror, posterize, chroma key…), volume and voice enhance. The ◆ next to a slider adds a
  **keyframe** to animate it.
- **Webcam on top (for streams):** right-click a clip → **Webcam on top…** (or the button under *Framing* in
  the Inspector). Drag a box around the streamer's webcam on a frame where it's visible, and optionally a second
  box around the gameplay to leave out chat or browser tabs; the result shows beside it as you draw. The webcam
  then fills the top of the Short, the content the rest, with captions on the line between them. Apply it to one
  Short or every Short in the project, and it can be remembered for the project (or the whole channel) so the
  agents build new Shorts that way. The webcam panel stays in step with the footage through cuts, trims, speed
  changes and restyling. **Remove webcam layout** in the same window takes it off.
- **Text and captions:** titles with any font on your PC, outline, shadow, glow, gradient, background box and
  ten entrance animations. Word-by-word captions from the transcript in six animation modes (pop, karaoke, box,
  one word, typewriter, plain), with emphasis words. Captions re-time themselves when you change the cut.
- **Transcript tab:** edit the video by editing its words. Select words and **Cut**: the footage is cut with
  them. One click removes silences or filler words.
- **Library tab:** styles, title presets, caption looks, 26 timeline effects, 11 transitions, colour looks, and
  every sound in your Sounds library. Drag onto the timeline or double-click.
  - *Camera:* zoom punch, slow zoom, pull-out, shake.
  - *Impact:* flash, zoom blur, shockwave, chromatic fringing, negative frame, glitch, whip, speed lines.
  - *Time and focus:* freeze frame, spotlight, dim.
  - *Looks:* bloom, light leak, VHS, duotone, tint, black & white, cinema bars, confetti, progress bar.
- **Finishing tools** (Inspector, with nothing selected): *Tidy the edit*, the *Ending*, and a cold open via the
  Copilot ("open with the line about the refund as a teaser").
- **Copilot tab:** type what you want ("cut the tangent about the weather", "make it feel cinematic", "add a
  whoosh into every zoom"). The Copilot uses the same edit tools you have; each thing it does is one Ctrl+Z.
  It can also see who is in the picture: "keep the guy on the left in frame" makes it list the people in each
  clip, then follow the one you mean with a smooth camera that cuts when the footage cuts ("calmer", "zoom in
  a bit" and "undo the reframe" work too). Right-click a clip → *Auto-reframe on…* does the same by hand.
  And it can put back footage that was cut: "the rally got cut out, add it back in" makes it read the source
  around the edit (what is in, what was left out, what comes before and after) and put that stretch back where it
  belongs. It can't see the picture, so it goes by what is said around the gap; say roughly where the missing
  part is if there are several. Right-click a clip → *Put back the … cut before/after this clip* does it by hand.
  Footage put back this way is left alone when the edit is tightened again.
- **Stretches where nobody talks** are not treated as dead air by the agents. While building a Short, the Editor
  looks at every stretch of 1.5 seconds or more with no talking and decides, from what was said just before it
  and right after it ended (plus sound, movement, and frames when its model can see), whether what happened in
  it belongs to the topic. Those are kept and marked (*Details → How the agents made this* says which and why);
  the rest are cut. The Judge is told which stretches were kept on purpose, and the Copilot's "remove silences"
  leaves long quiet stretches in for it to judge the same way. The **Remove silences** buttons you press
  yourself still cut every pause, apart from stretches that were kept or put back on purpose.
- **Details tab:** title, description, tags and hook; ask the Judge for a score; approve or reject with a reason.

Each *sequence* is one Short; a project can hold many. Duplicate a sequence to try a variation.

### Styles
A style sets captions, titles, colour, pacing (jump cuts, zoom punches), transitions and sound in one click.
There are 12 built in; tweak any of them with a live animated preview, or build your own. **Fonts…** lists every
installed font, imports your own `.ttf`/`.otf` files, and offers a free open-licence font pack.

### Sounds
Your own sound effects and music. **Add sounds…**, add a whole folder, or drop audio files on the page (files you
put in `data\sfx` or `data\music` are picked up too). Each sound is measured (length, how fast it hits, whether
it builds, tempo) and gets a line saying what it's *for* and where it goes ("1.5s build: place it just BEFORE a
reveal"). The agents can't hear, so that line is how they choose: edit it, or click **Describe my sounds with AI**.
Music also has a mood and a level. The agents ask for sounds and tracks by name, and the app lines them up: a hit
starts on its word, a riser ends on it.

Chart music gets copyright claims everywhere. For trending sounds, post without music and add the sound in the
TikTok / Instagram / Shorts app, where it's licensed.

### Train
Teach the agents how to edit by showing them Shorts:

1. Make a training set and add Shorts links (or **Top Shorts from a channel…** to take a channel's best performers).
2. **Study all**: each one is downloaded, *measured* (length, cut rate, speech pace, time to the first word,
   silence, music bed, colour) and *analysed* by a model (hook, structure, captions, pacing, sound).
3. **Build playbook**: the Trainer distils every breakdown, weighted by how well each Short performed, into
   rules, measured targets, and a new editing style ("Learned: …").

The playbook is then read by the Director, Editor, Packager, Judge and Copilot before every edit. You can edit its
text. **Your taste** is learned separately: the Coach reads your approvals, rejections, and what you changed by hand
after the agents finished.

Training teaches the agents what to do (it changes their instructions). It does not retrain the underlying model.

### Export
Tick the edits to render, then choose **where to**:

- **Save to a folder on this PC.** Full quality from the original footage, matching the preview exactly, loudness
  normalised to −14 LUFS. Optionally saves captions (`.srt`), the title/description/hashtags (`.txt`) and a cover
  image next to each video.
- **Publish to YouTube (nothing is kept on this PC).** Each edit is rendered to a temporary file, uploaded with
  its title, description, tags and credit line, and the temporary file is deleted. The edit then shows
  "▶ on YouTube" with a link.
- **Publish to YouTube and keep a copy.** Both.

**Connecting YouTube, once.** If ClipForge on this PC is already connected, click **Use my ClipForge connection**
and you're done. Otherwise you need your own Google Cloud project: enable *YouTube Data API v3*, create an OAuth
client of type *Desktop app*, download its JSON, click **Choose client file…**, then **Connect YouTube** and
sign in in your browser. The app only asks for permission to upload videos.

- Uploads are **private by default**; choose Unlisted or Public under *Visibility*, or change it on YouTube later.
- **Publishing needs cleared footage.** It is locked while a project's footage is marked "not cleared yet", and
  unlocks when you mark it as your own or used with the creator's permission (ClipForge's rule: draft freely,
  publish with permission). Saving drafts to a folder is never locked.
- Google signs you out every 7 days while your Google project is in *Testing* mode: connect again when asked.
- YouTube keeps uploads from unverified API projects private until Google has audited the project.
- Each upload uses 1,600 of your project's 10,000 free daily quota units: about 6 uploads a day.

### Settings
Models per agent, API keys, transcription model, export encoder, Judge strictness, download sign-in, tools.

**Local models and token limits.** Local models have small context windows, and thinking models spend their
output allowance reasoning before they answer. The app handles both so a run doesn't fail on them:

- it asks LM Studio / Ollama for the model's real context window (shown next to each local model);
- every request is built to fit that window: a long video becomes more requests rather than bigger ones, clips
  are planned in groups that fit, and catalogs are shortened for small windows;
- the answer's `max_tokens` is set to exactly what is left, so prompt + answer can't exceed the window;
- **Local models think: a little / not at all / as much as they like.** Whatever you choose, a model that
  thinks past its allowance is cut off and asked again without thinking;
- if the server still refuses a request, the app reads the real limit from the error, shrinks the request and
  retries;
- a local model that isn't loaded is loaded by the app with a 32k window, rather than left to LM Studio's small
  just-in-time default (a model you already have loaded is left as it is);
- local servers get one request at a time;
- a reply that is cut short still counts for the parts that arrived complete, and only the missing parts are asked for again;
- the free-form polish pass is skipped for local models with a window under 16k (it adds clutter there).

A bigger window still means better-informed agents: **Give the selected local model a 32k window** reloads it in
LM Studio with a 32,768-token context.

## Keyboard

| | |
|---|---|
| Space · K · L · J | play/pause · pause · play · back 1 s |
| ← → · Shift+← → | one frame · one second |
| S or Ctrl+B · C · V | split at playhead · razor tool · select tool |
| Delete · Shift+Delete | delete · ripple delete |
| Ctrl+Z · Ctrl+Y | undo · redo |
| Ctrl+C · Ctrl+V · Ctrl+D | copy · paste · duplicate |
| , and . | nudge selection one frame |
| M · T | add marker · add text |
| Ctrl+wheel · + − · \ | zoom timeline · zoom · fit |

## Where things live

```
.env                 your API keys
data/
  projects/<id>/     each project: project.json, downloaded footage, transcripts
  styles/            your styles and the ones learned in training
  training/          training sets, their downloads, playbooks, and taste.json (your reviews)
  fonts/             imported and downloaded fonts
  music/, sfx/       your music and sound effects (drop audio files in, or use the Sounds tab)
  sounds.json        what each sound is for (the catalog the agents read)
  luts/              imported .cube LUTs
  exports/           default export folder
  cache/             preview proxies and waveforms (safe to delete)
  runs.jsonl         every model call, with its prompt and reply
```

## Troubleshooting

| Problem | Fix |
|---|---|
| A run finished but made no clips | The project shows "made no clips" with the reason. Select it on Create and click **Resume** to search again. |
| The agents make dull picks | They're on the Mock model. Choose a real one in Settings. |
| A local model is slow | Set *Local models think* to **Not at all** in Settings (much faster, somewhat cruder picks), or use a cloud model for Scout and Editor. |
| A job stopped half-way | Select the project on Create and click **Resume**. Nothing finished is redone. |
| The agents never use my sounds | Check each sound's "what it's for" line on the Sounds tab: that line is all the agents know about it. |
| "did not return usable JSON" | Small models sometimes fail even after the automatic retry. Use a stronger model for that agent. |
| Download fails with a sign-in or challenge error | Update the downloader: `.venv\Scripts\python.exe -m pip install -U "yt-dlp[default]"`. Some sites need *Settings → Use my sign-in from*. |
| HTTP 429 from YouTube | It is rate-limiting your connection. Wait 15–60 minutes. |
| No captions / empty transcript | Select the video in Media and click **Transcribe**. Music-only videos have nothing to caption. |
| Preview stutters | Lower the preview quality (bottom right of the monitor). Exports are unaffected. |
| A style's font looks plain | That font isn't installed: Styles → Fonts… → Free font pack. |

## How it is built

```
studio/
  core/      model.py (timeline data) · ops.py (every edit operation = the agents' tools) · compositor.py
             (one frame renderer for preview and export) · effects.py · textrender.py · styles.py · export.py
             · autotools.py · ingest.py
  agents/    crew.py (Director → Scout ⇄ Critic → Editor → Showrunner → Packager → Judge, Coach) · flow.py
             (resumable jobs) · copilot.py · trainer.py · librarian.py (describes your sounds)
  budget.py  sizes every model request to the model's real context window
  media/     fetch.py (yt-dlp) · transcript.py (captions / Whisper) · probe.py (ffmpeg) · sfx.py · fonts.py
  ui/        the Qt interface
  llm.py, prompts.py, jobs.py, jsonutil.py, mock.py     carried over from ClipForge
```

Two design decisions matter most:

- **One set of edit tools.** Everything the interface does goes through `ops.Editor`. Those same methods are the
  catalog the agents are given, so the agents can do anything you can, and anything added later is available to both.
- **One frame renderer.** The preview and the exporter call the same compositor, so what you see is what you get.

## Use it responsibly

Only publish footage that is yours or that you have the creator's permission to use, and only music you're
licensed to use. Each project records which it is, descriptions carry a credit line for downloaded sources, and
publishing to YouTube stays locked until a project's footage is marked as cleared. Training downloads are only studied on your PC. For
permission requests and uploads, ClipForge itself has the outreach and YouTube tools.
