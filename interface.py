from model import GestureModel, GestureModelList
import tkinter as tk
import numpy as np


class Gesture:
    def __init__(self):
        self.coordinates = []
        self.done = False

    def set_start(self, tup):
        self.start = tup

    def append_coordinate(self, tup):
        if not self.done:
            self.coordinates.append(tup)

    def get_previous(self):
        if len(self.coordinates) == 0:
            return self.start
        else:
            return self.coordinates[-1]

    def end(self):
        x0 = self.start[0]
        y0 = self.start[1]
        self.coordinates = [
            (x - x0, y - y0)
            for x, y in self.coordinates
        ]
        self.done = True

    def to_numpy(self):
        return np.array(self.coordinates)


class GestureCanvas:
    def __init__(self, gesturemodellist=None):
        self.gesturemodellist = \
            gesturemodellist if gesturemodellist is not None else GestureModelList()
        self.gesturelist = []
        self.root = tk.Tk()
        self.canvas = tk.Canvas(self.root, width=400, height=400, bg='white')
        self.canvas.pack()

        self.text_output = tk.Text(self.root, height=3, width=50)
        self.text_output.pack()

        self.canvas.bind('<ButtonPress-1>', self._start_gesture)
        self.canvas.bind('<B1-Motion>', self._read_gesture)
        self.canvas.bind('<ButtonRelease-1>', self._end_gesture)

        self.label_pred = tk.Label(self.root, text="Prediction: —", cursor="hand2")
        self.label_pred.pack()
        self.label_pred.bind('<Button-1>', self._show_predictions)

        self.entry = tk.Entry(self.root, width=5)
        self.entry.pack(side=tk.LEFT)
        btn_correct = tk.Button(self.root, text="Correct", command=self.on_correct)
        btn_correct.pack(side=tk.LEFT)

        btn_wrong = tk.Button(self.root, text="Wrong", command=self.on_wrong)
        btn_wrong.pack(side=tk.LEFT)

        btn_undo = tk.Button(self.root, text="Undo", command=self.on_undo)
        btn_undo.pack(side=tk.LEFT)

        btn_save = tk.Button(self.root, text="Save", command=self.on_save)
        btn_save.pack(side=tk.LEFT)

        btn_load = tk.Button(self.root, text="Load", command=self.on_load)
        btn_load.pack(side=tk.LEFT)

        self.live_win = tk.Toplevel(self.root)
        self.live_win.title("Live")
        self.live_canvas = tk.Canvas(self.live_win)
        self.live_canvas.pack()

        self.live_win_act = tk.Toplevel(self.root)
        self.live_win_act.title("Live activation")
        self.live_canvas_act = tk.Canvas(self.live_win_act)
        self.live_canvas_act.pack()

        self.root.mainloop()

    def _start_gesture(self, e):
        self.canvas.delete('all')
        self.gesture = Gesture()
        self.gesture.set_start((e.x, e.y))

    def _read_gesture(self, e):
        self.canvas.create_line(*self.gesture.get_previous(), e.x, e.y)
        self.gesture.append_coordinate((e.x, e.y))

        input_vector = self.gesture.to_numpy()
        if input_vector.ndim < 2 or len(input_vector) < 2:
            return

        self.prediction = self.gesturemodellist.predict(input_vector)

        self.predicted = max(
            self.prediction,
            key=lambda x: x[1][1]
        )

        self.label_pred.config(
            text=f'Prediction: {self.predicted[0]} ({float(self.predicted[1][1].item())})')
        self.live_canvas.delete('all')
        self._show_predictions(chart=self.live_canvas)
        self.live_canvas_act.delete('all')
        self._show_activations(self.live_canvas_act)

    def _end_gesture(self, e):
        self.gesture.end()

        input_vector = self.gesture.to_numpy()
        if input_vector.ndim < 2 or len(input_vector) < 2:
            return
        self.prediction = self.gesturemodellist.predict(input_vector)

        if len(self.gesturemodellist) > 0:
            self.predicted = max(
                self.prediction,
                key=lambda x: x[1][1]
            )

            self.label_pred.config(
                text=f'Prediction: {self.predicted[0]} ({float(self.predicted[1][1].item())})')
            self.text_output.insert(tk.END, self.predicted[0])

        self.gesturelist.append(self.gesture)

    def on_correct(self):
        if self.gesture is not None:
            for m in self.gesturemodellist.as_list():
                if m.get_name() == self.predicted[0]:
                    label = 1
                else:
                    label = 0
                m.append_training_data((self.gesture.to_numpy(), label))
            self.gesturemodellist.batch_train()
        self.gesture = None

    def on_wrong(self):
        if self.gesture is not None:
            modelname = self.entry.get()
            if self.gesturemodellist.get_model(modelname) is None:
                self.gesturemodellist.append_model(GestureModel(modelname))

            for m in self.gesturemodellist.as_list():
                if m.get_name() == modelname:
                    label = 1
                else:
                    label = 0
                m.append_training_data((self.gesture.to_numpy(), label))
            self.gesturemodellist.batch_train()
        self.gesture = None

    def on_undo(self):
        self.gesturemodellist.remove_last_sample()
        self.gesturemodellist.batch_train()
        self.label_pred.config(text="Sample removed.")

    def on_save(self):
        self.gesturemodellist.save()
        self.label_pred.config(text="Models saved.")

    def on_load(self):
        self.gesturemodellist.load()
        self.label_pred.config(text="Models loaded.")

    def _show_predictions(self, e=None, chart=None):
        if not hasattr(self, 'prediction') or not self.prediction:
            return

        bar_width = 40
        spacing = 20
        chart_height = 200
        n = len(self.prediction)
        canvas_width = n * (bar_width + spacing) + spacing

        if chart is None:
            win = tk.Toplevel(self.root)
            win.title("Predictions")
            chart = tk.Canvas(
                win, width=canvas_width, height=chart_height + 2 * spacing, bg='white')
            chart.pack()
        else:
            chart.config(width=canvas_width, height=chart_height + 2 * spacing, bg='white')

        for idx, (name, (_, confidence)) in enumerate(self.prediction):
            confidence = float(confidence.item())
            x1 = spacing + idx * (bar_width + spacing)
            x2 = x1 + bar_width
            bar_height = confidence * chart_height
            y1 = spacing + (chart_height - bar_height)
            y2 = spacing + chart_height

            chart.create_rectangle(x1, y1, x2, y2, fill="#4a90d9")
            chart.create_text(
                (x1 + x2) / 2, y2 + spacing / 2, text=name)
            chart.create_text(
                (x1 + x2) / 2, y1 - spacing / 2, text=f'{confidence:.2f}')

    def _show_activations(self, chart=None, e=None):
        if not hasattr(self, 'prediction') or not self.prediction:
            return

        oval_size = 16
        gap = 4
        spacing = 20
        step = oval_size + gap
        n_neurons = len(self.prediction[0][1][0])
        n = len(self.prediction)
        canvas_width = n * (oval_size + spacing) + spacing
        canvas_height = spacing + n_neurons * step + spacing

        if chart is None:
            win = tk.Toplevel(self.root)
            win.title("Activations")
            chart = tk.Canvas(
                win, width=canvas_width, height=canvas_height, bg='white')
            chart.pack()
        else:
            chart.config(width=canvas_width, height=canvas_height, bg='white')

        max_abs = 0
        for m in self.gesturemodellist:
            max_abs = max(max_abs, np.abs(m.W2).max())

        for idx, (name, (a1, confidence)) in enumerate(self.prediction):
            m = self.gesturemodellist.get_model(name)
            W2 = m.W2
            W2 = (m.W2 / max_abs + 1) / 2
            x1 = spacing + idx * (oval_size + spacing)
            for i, activation in enumerate(a1):
                y1 = spacing + i * step
                chart.create_rectangle(
                    x1 - gap/2, y1 - gap/2,
                    x1 + oval_size + gap/2, y1 + oval_size + gap/2,
                    fill=weight_color(float(W2[i].item())),
                    outline=weight_color(float(W2[i].item())))
                chart.create_oval(
                    x1, y1, x1 + oval_size, y1 + oval_size,
                    fill=activation_color(float(activation)))
            chart.create_text(
                x1 + oval_size / 2, spacing + n_neurons * step + spacing / 2, text=name)

    def get_gestures(self):
        return self.gesturelist


def activation_color(value):
    if value < 0.5:
        t = value / 0.5
        r = int(t * 255)
        g = int(t * 255)
        b = 255
    else:
        t = (value - 0.5) / 0.5
        r = int((1 - t) * 255)
        g = 255
        b = int((1 - t) * 255)
    return f'#{r:02x}{g:02x}{b:02x}'


def weight_color(value):
    if value < 0.5:
        t = value / 0.5
        r = int(t * 255)
        g = 255
        b = 255
    else:
        t = (value - 0.5) / 0.5
        r = 255
        g = 255
        b = int((1 - t) * 255)
    return f'#{r:02x}{g:02x}{b:02x}'


if __name__ == "__main__":
    c = GestureCanvas()

    pass
