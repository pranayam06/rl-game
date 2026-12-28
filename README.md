# Carrot & Stick

Build levels, decide what's rewarded and punished, and watch an agent learn to navigate them with PPO.

Everything runs in your browser. There is nothing to install beyond Node 18 or later.

```sh
npm start        # then open http://localhost:5173
```

## How to play

1. **Pick or build a level.** Choose a tile under *Paint* and drag on the board. *Drive* lets you try the level yourself.
2. **Press Start training.** The board shows the current policy playing while practice runs in the background.
3. **Look for bad habits.** The trail is orange where the agent earned reward and blue where it lost some. *Show where it goes* adds a heatmap and marks deaths.
4. **Change the incentives.** You can do this without stopping training. Dotted lines on the charts show when rewards changed.

There are four ways to shape behavior:

| Tool | Use it when |
| --- | --- |
| **Rewards** | The habit is a common one. Each slider shows how often it happens and what it adds to the score. |
| **Painted zones** | The problem is a place. Paint zone A, B or C, then set its reward. |
| **Rules** | You can describe it, such as "time on the same tile above 1 s and distance to danger below 2". |
| **Thumbs** | You know it when you see it. Press G or B while watching to judge the last second of play. |

*What it's doing* suggests fixes for habits it detects.

### Things to try

- Train *The pocket* with the **Naive compass** recipe. It rewards straight-line distance, so the dead end becomes a trap.
- Set *Runs out of time* to 0 on *Spike alley*. The agent often learns that waiting is safer than trying.
- Turn on *Train on several at once*, then test the brain on a level it has never seen.

## Saving

Levels, rewards, saved brains and the latest brain are kept in this browser. Use **Export** to back up levels, rewards and the current brain to a file.

## How it works

| File | Role |
| --- | --- |
| `src/env.js` | Physics, sensors, and the events that can be rewarded |
| `src/ppo.js` | PPO: 16 parallel environments, GAE, clipped objective, separate policy and value networks |
| `src/nn.js` | Neural network, backpropagation and Adam |
| `src/rewards.js` | Reward weights, custom rules and recipes |
| `src/feedback.js` | Reward model learned from thumbs |
| `src/insights.js` | Habit detection |
| `src/worker.js` | Background training loop |
| `src/main.js`, `render.js`, `chart.js` | Interface |

The agent picks one of nine moves (eight directions or none) ten times a second. It senses walls and spikes along 12 rays, its own position and speed, and the direction of the goal, pickups and patrols.

To add a new rewardable event, add it to `SIGNALS` in `env.js`, set it in `step()`, and describe it in `SIGNAL_INFO` in `rewards.js`. The slider appears automatically.

## Tests

```sh
npm test             # simulation, gradients, rewards, feedback
npm run test:train   # trains every built-in level from scratch (a few minutes)
```
