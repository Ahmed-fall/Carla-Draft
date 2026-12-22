# Five-minute demo

Open the site, press **P**, then **→** for each view. **←** goes back, **P** leaves. The cursor hides after two seconds.

If the API or the network dies, keep going: the site switches to its bundled copy by itself.

> The demo pages show **simulated** numbers until the real precompute is loaded. Say so once, at view 2. The numbers in
> bold below are measured.

| Time | View | Do | Say |
|---|---|---|---|
| 0:00 | **1. The idea** | Drag the token budget down, then switch the command to Left. | "A driving model pays as much for empty sky as for a pedestrian. We spend patches where the car is about to go. This is a drawing of the idea, not the trained policy." |
| 0:45 | **2. One frame, half the tokens** | Move the budget from 0.50 to 0.35. Press "Drive it": the camera and the map play the plan together. | "Hatched blocks are merged: four tokens become one. 512 tokens drop to 257, then 179. The dashed car is the original plan. These demo numbers are simulated; the measured ones come at the end." |
| 1:45 | **3. Four methods, one budget** | Point at a block, then along a path. | "Same frame, same budget, four ways to choose. Random is the control. If a method can't beat random, its choices mean nothing." |
| 2:30 | **4. Take the camera away** | Drag the divider. | "Does it look at all? Blank the image and see if the plan moves. In our audit the path moved **1.66 m**, so yes, it steers by what it sees." |
| 3:15 | **5. Lie about the speed** | Point at the changed number in the prompt. | "Now the image stays and one number in the prompt is wrong. The speed plan moved **6.28 m**, against **5.64 m** with no camera. It copies its speedometer. An average error never shows you that." |
| 4:00 | **6. What we measured** | Switch to "Time per frame", then scroll to the patch map. | "Halving the tokens moves the path **5 to 12 cm**. At 35% the frame takes about **40%** less time. But APT does no better than random here, on 20 frames." |
| 4:40 | Close | | "Splitting before the encoder makes the encoder 5.6 times faster, but not the whole frame yet, because the language model still reads 512 tokens. Joining the two is next." |

## Questions to expect

- **"So does DriveSPLIT work?"** The policy does on synthetic scenes: 99.5% small-hazard recall at a 35% budget, against 50.4% for APT. It isn't trained on SimLingo yet, so the demo shows it as "Not trained yet".
- **"Is 6.28 really more than 5.64?"** The ratio is 1.11, with a 95% interval of 0.86 to 1.34. So: as much as the camera. We can't claim more.
- **"Why aren't those real camera frames?"** The dataset's licence doesn't let us republish them.
- **"Which method follows commands best?"** We can't rank them. 20 junction frames give intervals that are too wide.

## Before you present

1. `npm run build && npm start` (or `docker compose up` from `demo/`). Don't present from `npm run dev`.
2. Walk the six views once, so everything is cached.
3. Set the projector to 1280 × 720 or larger, browser zoom 100%.
