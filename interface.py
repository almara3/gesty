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
    def __init__(self):
        self.gesturelist = []
        self.root = tk.Tk()
        self.canvas = tk.Canvas(self.root, width=400, height=400, bg='white')
        self.canvas.pack()

        self.canvas.bind('<ButtonPress-1>', self._start_gesture)
        self.canvas.bind('<B1-Motion>', self._read_gesture)
        self.canvas.bind('<ButtonRelease-1>', self._end_gesture)

        self.root.mainloop()

    def _start_gesture(self, e):
        self.canvas.delete('all')
        self.gesture = Gesture()
        self.gesture.set_start((e.x, e.y))

    def _read_gesture(self, e):
        self.canvas.create_line(*self.gesture.get_previous(), e.x, e.y)
        self.gesture.append_coordinate((e.x, e.y))

    def _end_gesture(self, e):
        self.gesture.end()
        self.gesturelist.append(self.gesture)
        self.gesture = None

    def get_gestures(self):
        return self.gesturelist


c = GestureCanvas()
print([g.to_numpy() for g in c.get_gestures()])

pass
