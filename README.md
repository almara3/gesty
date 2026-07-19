# gesty

A mouse-gesture recognizer built from scratch in pure NumPy. One binary MLP per character, trained interactively through user feedback.

## How it works

Draw a gesture on the canvas. The models predict which character it is. You confirm or correct, and the models learn from your feedback in real time.

## Development approach

This project was built using guided prompting: an LLM and a human planned the architecture together, then the LLM prompted the human step by step to implement it. The human wrote the code, asked questions when stuck, and the LLM reviewed each iteration.

## Details

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design.

## Tech

- Python 3
- NumPy (model, preprocessing, training)
- tkinter (UI)
- matplotlib (loss plots)

## License

AGPL-3.0
