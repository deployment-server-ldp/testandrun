# Goodbye 2027 reel
Finished video: `goodbye-2027-reel.mp4` (1080x1920, 30 fps, 47.6 s).

Rebuild (needs Playwright, ffmpeg, numpy):
1. `node render.js master.mp4`
2. `python3 music.py music.wav`
3. `ffmpeg -i master.mp4 -i music.wav -c:v libx264 -crf 23 -maxrate 9M -bufsize 18M -pix_fmt yuv420p -af loudnorm=I=-15:TP=-1.5 -ar 48000 -c:a aac -b:a 192k -movflags +faststart goodbye-2027-reel.mp4`

Open `reel.html#play` in a browser for a silent live preview. Wording lives in the `text(...)` calls there.
