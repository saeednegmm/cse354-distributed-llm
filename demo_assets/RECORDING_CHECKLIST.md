# YouTube demo — recording checklist

A 2–3 minute, no-voice screen recording of the CSE354 distributed
LLM inference project. Open this on your phone or a second screen
while you record.

> **Heads-up: simulated vs. real LLM.** The two main demo runs use a
> stub LLM so you get clean throughput / latency numbers in seconds.
> If you also want the video to show a real model, add the **Real LLM
> proof** shot below — `python demo.py --real` extends the run with
> `run_real_llm_test.py`, which loads `distilgpt2` and prints a few
> actual generated answers. You'll need `pip install -r requirements.txt`
> first; the first launch downloads the model (~350 MB).

---

## Before you start

1. Close everything except what the recording will show:
   - One terminal window
   - File explorer pointing at the project folder
   - The `.docx` report (open in Word)
   - The `.pptx` deck (open in PowerPoint, in slideshow mode is best)
2. Terminal settings — readable from a YouTube thumbnail:
   - Font size **16–18 pt** minimum
   - Window size around **120 × 32** characters
   - Dark background, light text (default Windows Terminal is fine)
3. Recording resolution: **1920 × 1080** (1080p). OBS Studio is free
   and works well; the built-in Xbox Game Bar (`Win + G`) also works.
4. Hide notifications: turn on Do Not Disturb / Focus Assist.
5. Test run first: do a full dry run without recording, so you know
   how long the terminal output takes.

---

## The shot list (target ~2:30 total)

### Shot 1 — Title and folder (0:00 – 0:18)

- Show the project folder in File Explorer.
- Hover briefly over `README.md`, `main.py`, `demo.py`, the report,
  and the deck so the viewer sees what's there.
- Switch to the terminal.

### Shot 2 — Run the demo (0:18 – 1:30)

- In the terminal, type one command:
  ```
  python demo.py
  ```
- Press Enter. The script prints big banners and runs:
  - `main.py` (in-process pipeline, 500 users, 4 workers)
  - `run_failure_demo.py` (2000 users, kills 1 worker mid-test)
- **Don't touch the keyboard while it runs** — the script pauses
  between sections so the viewer can read each result.
- Total runtime is ~14 seconds; the captions assume ~70 seconds of
  on-screen time, so you can pause the recording briefly between
  the two demo sections in editing if you want viewers to read longer.

### Shot 3 — Show metrics file (1:30 – 1:36)

- Open `results/in_process.json` (or `results/failure_demo.json`)
  in the terminal or a text editor — just for ~5 seconds so the
  viewer sees the saved metrics.

### Shot 4 — Flip through the report (1:36 – 1:54)

- Switch to the open `CSE354_Project_Report.docx`.
- Scroll slowly from top to bottom — about 18 seconds. Don't stop
  to read; the viewer just needs to see it exists and looks polished.

### Shot 5 — Flip through the deck (1:54 – 2:12)

- Switch to `CSE354_Presentation.pptx`.
- Either advance through every slide in slideshow mode (~1.5 s per
  slide for 12 slides), or scroll the slide-sorter view.

### Optional Shot 5b — Real LLM proof (insert before Shot 6)

If you want the video to clearly show this is more than a simulation:

- In the terminal, run:
  ```
  python run_real_llm_test.py
  ```
- This uses `USE_REAL_LLM=true USE_REAL_RAG=true` automatically.
- The script first prints 2 sample Q/A pairs from the real model, then
  runs a 12-request load test through the same scheduler / load
  balancer / worker pipeline. On a typical laptop CPU it takes
  20–60 seconds end-to-end, most of it the one-time model load
  (cached afterwards).
- Captions for this shot are already in `captions.srt` (entries 13a–13b
  by timestamp); shift the later captions in your editor by however
  long the shot ends up taking.

### Shot 6 — Tests pass (2:12 – 2:22)

- Back to the terminal, type:
  ```
  python -m unittest discover -s tests
  ```
- Show the `Ran 14 tests ... OK` line.

### Shot 7 — Outro (2:22 – 2:35)

- Cut to a still title card with the team names and course code.
  (You can make this in PowerPoint: one slide, "CSE354 — Group
  Project Demo", names underneath, export as PNG.)

---

## Editing (any free tool — CapCut, DaVinci Resolve, Clipchamp)

1. Drop the recording on the timeline.
2. Import `demo_assets/captions.srt` as a subtitle track. Most
   editors auto-import SRT files; the timing is already set up
   for the shots above.
3. Add a free background music track at low volume (10–15 %).
   YouTube Audio Library has CC-0 tracks; pick something calm
   and instrumental.
4. (Optional) Speed up Shot 2 by 1.25 × so the terminal output
   feels punchier — but don't speed past the captions.
5. Export at 1080p, 30 fps, MP4 (H.264).

---

## Upload

- Title: **CSE354 — Distributed LLM Inference System (Project Demo)**
- Description: paste the contents of `README.md`, then the team names.
- Visibility: Unlisted (so only people with the link can view) unless
  the course requires Public.

---

## Quick fact-check before you publish

- [ ] Caption timing matches what's on screen
- [ ] No personal info or other browser tabs visible
- [ ] Team names spelled correctly on the outro card
- [ ] Video plays end-to-end without your cursor wandering
- [ ] Audio is muted (you said no voice) or has a low background track
