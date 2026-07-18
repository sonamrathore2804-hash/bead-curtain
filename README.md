# bead curtain

A hand-tracked bead curtain that reacts to your webcam feed. Reach in and the strands part around your hand like a real curtain; pinch a strand to grab and drag it.

## Run it

No build step. Serve the folder over HTTP (ES modules need this, `file://` won't work):

```
node serve.js
```

Then open `http://localhost:5522` in Chrome or Edge and click "begin" to grant camera access.

## How it works

- **Hand tracking:** MediaPipe Tasks Vision `HandLandmarker` (GPU delegate, CDN, no install) detects up to two hands per frame.
- **Curtain physics:** each string is a Verlet-integrated point chain with a pinned top anchor, gravity, and distance constraints — plus a bit of idle sway so it feels alive at rest.
- **Hand collision:** a convex hull over the 21 hand landmarks approximates your hand's silhouette each frame. Beads only move when that silhouette actually overlaps them, and ease toward the nearest point on its outline — like a curtain parting around something passing through it, not a magnet pulling strands in from a distance.
- **Pinch-and-drag:** thumb-to-index distance below a threshold grabs the nearest string; release lets it swing back with momentum.
- **Sound:** Web Audio API, a pentatonic/major/minor scale mapped across the screen, with distinct tones for "wrap" vs "pluck" triggers.

## Settings

The gear icon opens live controls for string density, beads per string, gravity, hand reach, bead color/accent/shape (circles, squares, mixed, or glitter), and sound (volume, scale, tone).
