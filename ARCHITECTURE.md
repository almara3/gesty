# gesty — Architecture

## Goal

Learn deep learning basics by building a gesture recognizer from scratch in pure NumPy.

## Core Idea

One model per character. Each model is a binary classifier that answers: "is this my character?" — yes or no.

When no model claims a gesture, that's the trigger to create a new model for a new character.

## Characters (to start)

O, Z, V — one model each.

## Pipeline

```
Mouse drawing (tkinter canvas)
  → Raw (x, y) path (variable length)
  → Preprocessing: resample to 32 fixed points, normalize to [0, 1]
  → Input vector: 64 values (32x + 32y)
  → MLP
  → Output: true / false
  → User feedback: "correct" / "wrong"
  → Backprop + update
```

## Model (per character)

```
Input(64) → Linear → Sigmoid → Hidden(32) → Linear → Sigmoid → Output(1)
```

- Sigmoid output interpreted as probability
- Threshold at 0.5 for true/false

## Training

Interactive — no pre-collected dataset.

1. User draws a gesture
2. Model predicts true/false
3. User gives feedback: correct or wrong
4. Model learns from the correction

### Learning strategy

- Early (few samples): update immediately after each feedback
- Later: batch updates
- Threshold to be felt out during development

### Sample buffer

- Keep a large rolling buffer of past (input, label) pairs
- Not all history, not just recent — large window
- Batch retrains use this buffer

## UI

tkinter

- Canvas for mouse drawing
- Display prediction
- Buttons for user feedback (correct / wrong)
- Character selector (which model to train/test)

## Tech

- Python 3
- NumPy only (for the model)
- tkinter (for the UI, built-in)
- No other dependencies
