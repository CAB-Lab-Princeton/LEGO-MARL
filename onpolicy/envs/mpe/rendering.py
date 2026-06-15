# rendering_matplotlib.py

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# -------------------------------------------------------------------
# transforms attached to individual geoms (just translation here)
# -------------------------------------------------------------------
class Transform:
    def __init__(self, translation=(0.0, 0.0), rotation=0.0, scale=(1.0, 1.0)):
        self.translation = translation
        self.rotation    = rotation    # currently unused
        self.scale       = scale       # currently unused

    def set_translation(self, x, y):
        self.translation = (float(x), float(y))

    def set_rotation(self, r):
        self.rotation = float(r)

    def set_scale(self, sx, sy):
        self.scale = (float(sx), float(sy))


# -------------------------------------------------------------------
# base class for all shapes
# -------------------------------------------------------------------
class Geom:
    def __init__(self):
        self.color      = (0, 0, 0, 1)
        self.linewidth  = 2.0
        self.transforms = []   # list of Transform instances

    def set_color(self, r, g, b, alpha=1):
        self.color = (r, g, b, alpha)

    def set_linewidth(self, w):
        self.linewidth = w

    def add_attr(self, attr):
        if isinstance(attr, Transform):
            self.transforms.append(attr)

    def _get_translation(self):
        # aggregate translations
        tx = sum(t.translation[0] for t in self.transforms)
        ty = sum(t.translation[1] for t in self.transforms)
        return tx, ty

    def draw(self, ax):
        raise NotImplementedError


# -------------------------------------------------------------------
# circle, polygon, polyline and line classes
# -------------------------------------------------------------------
class Circle(Geom):
    def __init__(self, radius=10, res=30, filled=True):
        super().__init__()
        self.radius = radius
        self.filled = filled

    def draw(self, ax):
        cx, cy = self._get_translation()
        circ = plt.Circle(
            (cx, cy),
            self.radius,
            facecolor=self.color if self.filled else "none",
            edgecolor=self.color,
            linewidth=self.linewidth,
        )
        ax.add_patch(circ)


class Polygon(Geom):
    def __init__(self, v, filled=True):
        super().__init__()
        self.v = np.array(v)
        self.filled = filled

    def draw(self, ax):
        tx, ty = self._get_translation()
        pts = self.v + np.array([tx, ty])
        poly = plt.Polygon(
            pts,
            closed=True,
            facecolor=self.color if self.filled else "none",
            edgecolor=self.color,
            linewidth=self.linewidth,
        )
        ax.add_patch(poly)


class PolyLine(Geom):
    def __init__(self, v, close):
        super().__init__()
        self.v = np.array(v)
        self.close = close

    def draw(self, ax):
        tx, ty = self._get_translation()
        pts = self.v + np.array([tx, ty])
        xs, ys = pts[:, 0], pts[:, 1]
        if self.close:
            xs = np.append(xs, xs[0])
            ys = np.append(ys, ys[0])
        ax.plot(xs, ys, color=self.color, linewidth=self.linewidth)


class Line(Geom):
    def __init__(self, start=(0, 0), end=(0, 0)):
        super().__init__()
        self.start = np.array(start)
        self.end   = np.array(end)

    def draw(self, ax):
        tx, ty = self._get_translation()
        xs = [self.start[0] + tx, self.end[0] + tx]
        ys = [self.start[1] + ty, self.end[1] + ty]
        ax.plot(xs, ys, color=self.color, linewidth=self.linewidth)


# -------------------------------------------------------------------
# make_… functions to match the original API
# -------------------------------------------------------------------
def make_circle(radius=10, res=30, filled=True):
    return Circle(radius, res, filled)


def make_polygon(v, filled=True):
    return Polygon(v, filled)


def make_polyline(v):
    return PolyLine(v, close=False)


def make_capsule(length, width):
    raise NotImplementedError("make_capsule not implemented for matplotlib renderer")


# -------------------------------------------------------------------
# the new Viewer using Agg canvas and tostring_argb
# -------------------------------------------------------------------
class Viewer:
    def __init__(
        self,
        width,
        height,
        display=None,
        gif_path="render.gif",
        fps=10,
    ):
        self.width    = width
        self.height   = height
        self.bounds   = None
        self.frames   = []
        self.gif_path = gif_path
        self.fps      = fps

        # create figure and attach Agg canvas
        self.fig, self.ax = plt.subplots(
            figsize=(width / 100.0, height / 100.0), dpi=100
        )
        self.canvas = FigureCanvas(self.fig)
        self.ax.set_axis_off()

        self.geoms         = []
        self.onetime_geoms = []

    def add_geom(self, geom):
        self.geoms.append(geom)

    def add_onetime(self, geom):
        self.onetime_geoms.append(geom)

    def set_bounds(self, left, right, bottom, top):
        self.bounds = (left, right, bottom, top)
        self.ax.set_xlim(left, right)
        self.ax.set_ylim(bottom, top)
        self.ax.set_aspect("equal")
        self.ax.set_axis_off()

    def render(self, return_rgb_array=False):
        # clear and redraw
        self.ax.cla()
        self.ax.set_axis_off()
        if self.bounds:
            l, r, b, t = self.bounds
            self.ax.set_xlim(l, r)
            self.ax.set_ylim(b, t)
            self.ax.set_aspect("equal")

        # draw all geoms
        for g in self.geoms + self.onetime_geoms:
            g.draw(self.ax)
        self.onetime_geoms = []

        if return_rgb_array:
            # draw to Agg canvas
            self.canvas.draw()
            # capture ARGB buffer
            w, h = self.canvas.get_width_height()
            argb = np.frombuffer(self.canvas.tostring_argb(), dtype=np.uint8)
            argb = argb.reshape(h, w, 4)
            # drop alpha, reorder to RGB
            buf = argb[:, :, 1:4]
            self.frames.append(buf)
            return buf
        else:
            return None

    def close(self):
        # save GIF if frames collected
        if self.frames:
            imgs = [Image.fromarray(f) for f in self.frames]
            imgs[0].save(
                self.gif_path,
                save_all=True,
                append_images=imgs[1:],
                duration=int(1000 / self.fps),
                loop=0,
            )
        plt.close(self.fig)
