# SPDX-License-Identifier: GPL-3.0-or-later
"""Axis Lines - IngeTrazo plugin.

Draws axis lines (centerlines) for the selected objects
along the object's own orientation, never along world
axes picked at random. The orientation is read from the
geometry itself, from the principal axes of its points:
the Longitudinal axis runs along the main length, the
Transverse axis across the width and the Sagittal axis
through the thickness or height. The three axes are
mutually perpendicular, pass through the centroid and
span the object's projected bounds along each axis,
overshooting them on both sides by the Extension
value, the way a centreline overshoots the outline it
refers to in a technical drawing. If a curve is
detected in the plane of an axis - a bent tube, a
curved wall or slab - that axis line is itself curved,
calculated as the equidistant offset average of the
form: in each slice across the bend the axis point is
the mean of the inner and outer sides, at the same
distance from both along the whole length, ends
included, the way the meeting line of two offsets
respects equidistance. It is sampled in small,
near-equal tangent steps, so the line reads as a
curved inset, never as broken straight pieces or a
smoothed line flattened toward its chord, and it
overshoots both ends smoothly along the curve. A straight
object keeps a straight axis line, so the axes follow
the object instead of landing at arbitrary angles. A
round end is not a bend: on a D-shaped slab the
longitudinal line is the straight equidistant
centreline between the parallel sides, the transverse
line is straight across the width through the centre
of the form, and neither is corrupted into a copy of
the other by the narrowing of the semicircular end.
The orientation itself is read from the form sampled
along its edges, never from the bare vertices: on a
short flat D face the arc facets would otherwise
outweigh the two vertices of each parallel side and
point the frame diagonally across the form. A
form combining a curve with a straight run keeps one
longitudinal line through both: the equidistant
midline follows the arc and then the straight,
never looping back on itself, and overshoots each
end along its own end direction. On a curved
form the transverse line is not curved: it is the straight radial segment
across the width at its station on the midline, with
equidistant ends, the way a station line crosses a
curved wall. There is no quantity to set per axis
type: the form itself is interpreted, segment by
segment. A curved slab in plan with a straight
extension, for example, gets one combination axis:
a curved axis segment concatenated with a straight
axis segment, counted and drawn as the single
longitudinal axis it is. The straight segment is
seated exactly on the offset midline of the
straight sides - equidistant from both, collinear
along the whole straight run and overshooting the
end cap by the Extension - and it meets the curved
segment at their intersection, the miter point of
the two offset lines, even where the straight run
joins the curve at a kink instead of tangentially.
It never deviates toward one side in the straight
run and never stops at the curve. The edges of the
form are sampled along their length when the form
is read, so a straight run known only by its corner
vertices is still read as the run it is. The
transverse and sagittal axes are likewise single
lines read from the form. Where the geometry itself
leaves a direction undefined, such as the cross axes
of a round cylinder, a fixed convention picks it, so
the same object always gets the same axes.

The reading is parsimonious: a straight axis is
preferred, and a curved one must earn its place. The
frame is snapped to the orthogonal triad of side
directions the form itself repeats - long parallel
edges and large flat faces - so a rotated box gets
its sides' directions, a cone and a pyramid their
symmetry frame, and a wedge its length, width and
height rather than its slope. Triangulation diagonals
shared by coplanar faces are not sides and are never
read as such. Straight axes cross at the centre of
the form's bounds in its own frame. A tapered form -
cone, pyramid, wedge, triangular prism - whose
cross-section shrinks along the axis is not bent,
however its slice centroids wander: a bent form
keeps its thickness across the bend, and only then
is the axis curved, as the equidistant offset
average. Two straight arms, as in an L, are read as
two straight segments meeting at their intersection.

Select one or more objects - groups, faces or loose
edges - tick the axes wanted (Longitudinal and
Transverse by default), set the Extension (0.5 by
default) and click "Draw axis lines". The selection is
read when the button is clicked, so there is nothing
to capture first. With "One set per object" ticked
(the default) every separate object gets its own set
of axis lines in its own orientation. Separate means
connected: geometry inside one group is split into
connected components - faces and edges joined through
shared vertices - so a prism and a curved slab stored
in the same group are two objects and never share an
axis line, while pieces that touch or join stay one
object. Unticked, a single set is drawn for the
combined points of the whole selection, as asked.
The lines are created as loose edges,
with no faces, in a new group named "Axis lines"; the
selected objects are kept untouched, and drawing again
adds another group, so earlier axis lines can be
deleted as one group. Points are read in world
coordinates, applying group placements, so an
instanced or moved object gets its axis lines where it
actually stands.
"""

from __future__ import annotations

import heapq
import math
import time
import traceback
from collections import deque

from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFormLayout, QLabel,
    QMessageBox, QPushButton,
    QVBoxLayout, QWidget,
)

try:
    from core.group import Group, iter_placements
    from core.mesh import Mesh
    CORE_OK = True
    CORE_ERROR = None
except Exception as exc:  # pragma: no cover
    try:
        from core.group import Group
        from core.mesh import Mesh
        iter_placements = None
        CORE_OK = True
        CORE_ERROR = None
    except Exception:  # pragma: no cover
        Group = Mesh = iter_placements = None
        CORE_OK = False
        CORE_ERROR = exc

try:
    from tools.base import Tool
except Exception:  # pragma: no cover
    try:
        from plugins import Tool
    except Exception:  # pragma: no cover
        Tool = object

try:
    from views.extension_api import ExtensionApp
except Exception:  # pragma: no cover
    ExtensionApp = None

PLUGIN_NAME = "Axis Lines"
GROUP_NAME = "Axis lines"
EPS = 1.0e-9
AXES = ("Longitudinal", "Transverse", "Sagittal")


# ---------------------------------------------------------------- geometry
# Plain tuples, so the axis math is testable without Qt.

def bounds_of(points):
    """(low, high) corner tuples of a non-empty point list."""
    low = tuple(min(point[i] for point in points)
                for i in range(3))
    high = tuple(max(point[i] for point in points)
                 for i in range(3))
    return low, high


def centre_of(points):
    """Centre of the bounds of a non-empty point list."""
    low, high = bounds_of(points)
    return tuple((low[i] + high[i]) / 2.0 for i in range(3))


def _unique(points):
    """Points with exact duplicates removed, order kept.

    Face and edge reading repeats shared vertices many
    times; counting each once keeps a heavily shared
    corner from dragging the centroid and the principal
    axes toward itself.
    """
    seen = set()
    unique = []
    for point in points:
        key = tuple(round(float(point[i]), 9)
                    for i in range(3))
        if key not in seen:
            seen.add(key)
            unique.append(tuple(float(point[i])
                                for i in range(3)))
    return unique


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _unit(vector):
    length = _dot(vector, vector) ** 0.5
    if length <= EPS:
        return None
    return tuple(component / length for component in vector)


def _signed(vector):
    """Deterministic sign: largest component positive.

    Ties break toward X, then Y, then Z, so the same
    geometry always yields the same direction, never a
    sign that flips between runs or point orders.
    """
    index = max(range(3), key=lambda i: (abs(vector[i]),
                                         -i))
    if vector[index] < 0.0:
        return tuple(-component for component in vector)
    return vector


def _eigen_symmetric(matrix):
    """Eigenpairs of a symmetric 3x3 matrix, Jacobi method.

    Returns [(value, unit vector), ...] sorted by value,
    largest first. Pure arithmetic, so the axis math
    needs no numeric library inside IngeTrazo.
    """
    a = [list(row) for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(3)]
         for i in range(3)]
    for _sweep in range(64):
        off = (a[0][1] ** 2 + a[0][2] ** 2
               + a[1][2] ** 2) ** 0.5
        if off <= 1.0e-14:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            if abs(a[p][q]) <= 1.0e-15:
                continue
            theta = 0.5 * math.atan2(2.0 * a[p][q],
                                 a[q][q] - a[p][p])
            c = math.cos(theta)
            s = math.sin(theta)
            for k in range(3):
                akp = c * a[k][p] - s * a[k][q]
                akq = s * a[k][p] + c * a[k][q]
                a[k][p] = akp
                a[k][q] = akq
            for k in range(3):
                apk = c * a[p][k] - s * a[q][k]
                aqk = s * a[p][k] + c * a[q][k]
                a[p][k] = apk
                a[q][k] = aqk
            for k in range(3):
                vkp = c * v[k][p] - s * v[k][q]
                vkq = s * v[k][p] + c * v[k][q]
                v[k][p] = vkp
                v[k][q] = vkq
    pairs = []
    for i in range(3):
        vector = _unit((v[0][i], v[1][i], v[2][i]))
        pairs.append((a[i][i], vector))
    pairs.sort(key=lambda pair: pair[0], reverse=True)
    return pairs


_WORLD = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
          (0.0, 0.0, 1.0))


def _reference_perpendicular(direction):
    """Fixed perpendicular to a direction, by convention.

    Used only where the geometry leaves the cross axes
    undefined, as for a round cylinder: the world axis
    least aligned with the direction is projected onto
    the perpendicular plane. The choice depends only on
    the direction, so it is the same on every run.
    """
    reference = min(_WORLD,
                    key=lambda axis: abs(_dot(axis,
                                              direction)))
    projected = tuple(
        reference[i] - _dot(reference, direction)
        * direction[i] for i in range(3))
    return _signed(_unit(projected))


def _reference_in_plane(normal):
    """Fixed in-plane direction, by the same convention.

    For a form whose two in-plane extents are equal,
    such as a disk: the world axis most aligned with
    the plane, projected into it.
    """
    reference = max(_WORLD,
                    key=lambda axis: abs(_dot(axis, normal))
                    * -1.0)
    projected = tuple(
        reference[i] - _dot(reference, normal) * normal[i]
        for i in range(3))
    unit = _unit(projected)
    if unit is None:
        return _reference_perpendicular(normal)
    return _signed(unit)


def principal_frame(points):
    """Centroid and object axes of a point set.

    Returns (centroid, directions, spans), where
    directions are the unit Longitudinal, Transverse
    and Sagittal axes - main length, width and
    thickness, ordered by projected extent - and spans
    are the (low, high) projections of the points on
    each axis, relative to the centroid. The frame is
    right-handed, the longitudinal and transverse signs
    follow the fixed convention in ``_signed`` and the
    sagittal axis completes the frame, so a curved
    object gets the axes of its overall form
    deterministically, never random directions.
    """
    unique = _unique(points)
    count = len(unique)
    centroid = tuple(sum(point[i] for point in unique)
                     / count for i in range(3))
    covariance = [[0.0] * 3 for _row in range(3)]
    for point in unique:
        delta = [point[i] - centroid[i] for i in range(3)]
        for i in range(3):
            for j in range(3):
                covariance[i][j] += delta[i] * delta[j]
    for i in range(3):
        for j in range(3):
            covariance[i][j] /= count
    pairs = _eigen_symmetric(covariance)
    values = [max(pair[0], 0.0) for pair in pairs]
    directions = [pair[1] for pair in pairs]
    scale = max(values[0], EPS)
    near = 0.04 * scale
    if values[0] - values[2] <= near:
        # No preferred direction at all (a point, a
        # sphere, a cube): the world frame, by
        # convention, rather than a numeric accident.
        directions = list(_WORLD)
    elif values[0] - values[1] <= near:
        # Equal in-plane extents (a disk): keep the
        # plane normal the geometry defines and fix the
        # in-plane axes by convention.
        sagittal = _signed(directions[2])
        longitudinal = _reference_in_plane(sagittal)
        transverse = _cross(sagittal, longitudinal)
        directions = [longitudinal, transverse, sagittal]
    elif values[1] - values[2] <= near:
        # Equal cross extents (a rod, a round cylinder):
        # keep the length direction the geometry defines
        # and fix the cross axes by convention.
        longitudinal = _signed(directions[0])
        transverse = _reference_perpendicular(longitudinal)
        sagittal = _cross(longitudinal, transverse)
        directions = [longitudinal, transverse, sagittal]
    else:
        directions = [_signed(direction)
                      for direction in directions]
    # Label by projected extent: longitudinal is the
    # main length, transverse the width, sagittal the
    # thickness, even where variance alone would order
    # a curved form differently.
    spans = []
    for direction in directions:
        projections = [_dot(tuple(point[i] - centroid[i]
                                  for i in range(3)),
                            direction)
                       for point in unique]
        spans.append((min(projections), max(projections)))
    # Equal extents keep their order, so the fixed
    # cross-axis convention of a round form is not
    # swapped by a rounding difference.
    order = [0, 1, 2]
    for i in range(3):
        for j in range(i + 1, 3):
            extent_i = spans[order[i]][1] - spans[order[i]][0]
            extent_j = spans[order[j]][1] - spans[order[j]][0]
            if extent_j > extent_i * (1.0 + 1.0e-9) + EPS:
                order[i], order[j] = order[j], order[i]
    directions = [directions[i] for i in order]
    spans = [spans[i] for i in order]
    # Right-handed frame; flipping the sagittal sign
    # does not move its line.
    if _dot(_cross(directions[0], directions[1]),
            directions[2]) < 0.0:
        directions[2] = tuple(-component
                              for component in directions[2])
        spans[2] = (-spans[2][1], -spans[2][0])
    return centroid, directions, spans


def _slice_centroids(unique, centroid, direction,
                     low, high):
    """Centroids of slices along one axis, or [].

    The points are binned by their projection on the
    axis and each filled bin contributes its centroid.
    Too few filled bins, or bins covering only part of
    the span - the corners of a box, for example -
    cannot show a curve, so they return [] and the
    axis stays straight.
    """
    span = high - low
    if span <= EPS or len(unique) < 12:
        return []
    bins = int(round(len(unique) ** 0.5))
    bins = max(7, min(21, bins))
    groups = [[] for _index in range(bins)]
    for point in unique:
        delta = tuple(point[i] - centroid[i]
                      for i in range(3))
        t = _dot(delta, direction)
        index = int((t - low) / span * bins)
        index = max(0, min(bins - 1, index))
        groups[index].append(point)
    filled = [group for group in groups if len(group) >= 2]
    if len(filled) < 5:
        return []
    first = groups.index(filled[0])
    last = bins - 1 - groups[::-1].index(filled[-1])
    if (last - first + 1) < 0.7 * bins:
        return []
    centroids = []
    for group in filled:
        centroids.append(tuple(
            sum(point[i] for point in group) / len(group)
            for i in range(3)))
    return centroids


def _reslice(unique, line, cross_directions):
    """Equidistant slice points across a midline, or None.

    Each point joins the bin of its nearest place along
    the polyline, bins split by arc length. The point
    for a bin is not the centroid of its points - a
    centroid sits wherever the sampling is dense, and
    smoothing centroids flattens the bend. It is the
    offset average of the bin: along each direction
    across the line, the midpoint between the nearest
    and farthest points of the bin, so the axis point
    is equidistant from the two sides of the form in
    that slice, the way the meeting line of two offsets
    is. An empty bin means the line has left the form,
    so the caller keeps the previous line.
    """
    bins = len(line)
    lengths = []
    total = 0.0
    for start, end in zip(line, line[1:]):
        length = sum((end[i] - start[i]) ** 2
                     for i in range(3)) ** 0.5
        lengths.append(length)
        total += length
    if total <= EPS:
        return None
    groups = [[] for _index in range(bins)]
    for point in unique:
        best = None
        travelled = 0.0
        for index, (start, end) in enumerate(
                zip(line, line[1:])):
            step = tuple(end[i] - start[i] for i in range(3))
            denom = _dot(step, step)
            if denom <= EPS:
                travelled += lengths[index]
                continue
            ratio = _dot(tuple(point[i] - start[i]
                               for i in range(3)),
                         step) / denom
            ratio = max(0.0, min(1.0, ratio))
            near = tuple(start[i] + step[i] * ratio
                         for i in range(3))
            distance = sum((point[i] - near[i]) ** 2
                           for i in range(3))
            if best is None or distance < best[0]:
                best = (distance,
                        travelled + lengths[index] * ratio)
            travelled += lengths[index]
        index = int(best[1] / total * bins)
        groups[max(0, min(bins - 1, index))].append(point)
    if any(len(group) < 2 for group in groups):
        return None
    points = []
    widths = []
    for index, group in enumerate(groups):
        before = line[max(0, index - 1)]
        after = line[min(bins - 1, index + 1)]
        tangent = _unit(tuple(after[i] - before[i]
                              for i in range(3)))
        point = [sum(item[i] for item in group) / len(group)
                 for i in range(3)]
        width = 0.0
        if tangent is not None:
            for reference in cross_directions:
                across = _unit(tuple(
                    reference[i]
                    - _dot(reference, tangent) * tangent[i]
                    for i in range(3)))
                if across is None:
                    continue
                projections = [_dot(item, across)
                               for item in group]
                if not width:
                    width = max(projections) \
                        - min(projections)
                middle = (min(projections)
                          + max(projections)) / 2.0
                shift = middle - _dot(tuple(point), across)
                point = [point[i] + across[i] * shift
                         for i in range(3)]
        points.append(tuple(point))
        widths.append(width)
    return points, widths


# Largest tangent turn allowed between two drawn
# segments of a curved axis. At four degrees the
# polyline reads as a curve, not as broken lines.
_MAX_TURN = math.radians(4.0)


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _fit_circle(points):
    """Least-squares circle through 2D points, or None.

    Returns (centre_t, centre_u, radius, worst radial
    residual). Algebraic fit; the midline points it is
    given are already the concentric average, so the
    fit only has to describe them, not the form.
    """
    count = len(points)
    if count < 3:
        return None
    # Solve t^2 + u^2 + D t + E u + F = 0 in the
    # least-squares sense (normal equations, 3x3).
    rows = []
    rhs = []
    for t, u in points:
        rows.append((t, u, 1.0))
        rhs.append(-(t * t + u * u))
    matrix = [[sum(rows[k][i] * rows[k][j]
                    for k in range(count))
               for j in range(3)] for i in range(3)]
    vector = [sum(rows[k][i] * rhs[k] for k in range(count))
              for i in range(3)]
    for i in range(3):
        pivot = max(range(i, 3),
                    key=lambda r: abs(matrix[r][i]))
        if abs(matrix[pivot][i]) <= EPS:
            return None
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        vector[i], vector[pivot] = vector[pivot], vector[i]
        for r in range(i + 1, 3):
            factor = matrix[r][i] / matrix[i][i]
            for c in range(i, 3):
                matrix[r][c] -= factor * matrix[i][c]
            vector[r] -= factor * vector[i]
    solution = [0.0, 0.0, 0.0]
    for i in (2, 1, 0):
        rest = sum(matrix[i][j] * solution[j]
                   for j in range(i + 1, 3))
        solution[i] = (vector[i] - rest) / matrix[i][i]
    centre_t = -solution[0] / 2.0
    centre_u = -solution[1] / 2.0
    radius_sq = (centre_t ** 2 + centre_u ** 2
                 - solution[2])
    if radius_sq <= EPS:
        return None
    radius = radius_sq ** 0.5
    worst = max(abs(((t - centre_t) ** 2
                     + (u - centre_u) ** 2) ** 0.5 - radius)
                for t, u in points)
    return centre_t, centre_u, radius, worst



def _equidistant_arc_axis(unique, centroid, directions,
                          axis, others, dominant,
                          extension):
    """Curved axis as the equidistant offset average.

    When the form bends around one centre, the axis is
    calculated the way an offset is, not smoothed from
    slice centroids: angular slices around the centre
    cut across the bend, and in each slice the axis
    radius is the mean of the inner and outer radii of
    the form there, so every axis point is equidistant
    from the two sides along its radial line. For a
    form of constant width that radius is constant -
    the concentric arc halfway between the inner and
    outer edges, at the same distance from both along
    the whole length, ends included. The centre is the
    one that makes those slice means agree best, found
    by downhill search; a form no single centre bends,
    as in an S-curve, keeps a large disagreement and
    returns None for the spline path. The coordinate
    across the plane of the bend is likewise the mean
    of its extremes in each slice, equidistant from
    the sides across the width. The line is sampled in
    small equal tangent steps and continued past both
    ends along the same arc by the Extension.
    """
    coords = []
    for point in unique:
        delta = tuple(point[i] - centroid[i]
                      for i in range(3))
        coords.append((_dot(delta, directions[axis]),
                       _dot(delta,
                            directions[others[dominant]]),
                       _dot(delta,
                            directions[others[1 - dominant]])))
    count = len(coords)
    span_t = max(coord[0] for coord in coords) \
        - min(coord[0] for coord in coords)
    if span_t <= EPS or count < 12:
        return None
    ordered = sorted(coords)
    third = max(1, count // 3)
    middle = ordered[third:count - third] or ordered
    ends = ordered[:third] + ordered[count - third:]
    bulge = (sum(coord[1] for coord in middle) / len(middle)
             - sum(coord[1] for coord in ends) / len(ends))
    if abs(bulge) <= EPS:
        return None
    sign = 1.0 if bulge > 0.0 else -1.0
    bins = max(9, min(25, count // 4))
    sample = coords[::max(1, count // 500)]

    def slices(centre_t, centre_u, data=None):
        """Angular slice extremes around a centre."""
        if data is None:
            data = coords
        angles = [math.atan2(coord[1] - centre_u,
                             coord[0] - centre_t)
                  for coord in data]
        mean = math.atan2(
            sum(math.sin(angle) for angle in angles),
            sum(math.cos(angle) for angle in angles))
        turned = []
        for angle in angles:
            offset = angle - mean
            while offset > math.pi:
                offset -= 2.0 * math.pi
            while offset <= -math.pi:
                offset += 2.0 * math.pi
            turned.append(offset)
        low, high = min(turned), max(turned)
        if high - low < 0.15 or high - low > 4.7:
            return None
        groups = [[] for _index in range(bins)]
        for coord, angle in zip(data, turned):
            index = int((angle - low) / (high - low) * bins)
            groups[max(0, min(bins - 1, index))].append(
                (angle, coord))
        result = []
        for index, group in enumerate(groups):
            if len(group) < 2:
                continue
            radii = [((coord[0] - centre_t) ** 2
                      + (coord[1] - centre_u) ** 2) ** 0.5
                     for _angle, coord in group]
            across = [coord[2] for _angle, coord in group]
            result.append({
                "index": index,
                "angle": low + (high - low)
                * (index + 0.5) / bins,
                "inner": min(radii),
                "outer": max(radii),
                "mid": (min(radii) + max(radii)) / 2.0,
                "width": max(radii) - min(radii),
                "across": (min(across) + max(across)) / 2.0,
            })
        if len(result) < 5:
            return None
        return low, high, mean, turned, result

    def objective(centre_t, centre_u):
        found = slices(centre_t, centre_u, sample)
        if found is None:
            return None
        _low, _high, _mean, _turned, result = found
        if len(result) < 0.7 * bins:
            return None
        median_width = _median([item["width"]
                                for item in result])
        full = [item for item in result
                if item["width"] >= 0.55 * median_width]
        if len(full) < 5:
            return None
        mids = [item["mid"] for item in full]
        widths = [item["width"] for item in full]
        mean_mid = sum(mids) / len(mids)
        if mean_mid < 0.2 * span_t \
                or mean_mid > 4.0 * span_t:
            return None
        mean_width = sum(widths) / len(widths)
        variance_mid = sum((mid - mean_mid) ** 2
                           for mid in mids) / len(mids)
        variance_width = sum(
            (width - mean_width) ** 2
            for width in widths) / len(widths)
        # Slices that do not carry both sides count
        # against a centre: far from the true centre
        # only the middle slices look concentric, and
        # without this term the search would settle
        # there on a flattened arc.
        partial = 1.0 - len(full) / bins
        return (variance_mid + 0.25 * variance_width
                + partial * 0.25 * median_width ** 2)

    # A first centre from the sides themselves: the
    # extreme points of slices along the axis lie on
    # the inner and outer edges, and a circle fitted
    # to each side gives two centres whose mean is the
    # centre both offsets share. The downhill search
    # below only refines it, so it cannot wander to a
    # distant centre where the middle slices alone
    # look concentric.
    slice_groups = [[] for _index in range(bins)]
    low_t = min(coord[0] for coord in coords)
    for coord in coords:
        index = int((coord[0] - low_t) / span_t * bins)
        slice_groups[max(0, min(bins - 1, index))].append(
            coord)
    ranges = []
    for group in slice_groups:
        if group:
            values = [coord[1] for coord in group]
            ranges.append(max(values) - min(values))
    widest_range = max(ranges) if ranges else 0.0
    side_centres = []
    for extreme in (min, max):
        side = []
        for group in slice_groups:
            if not group:
                continue
            values = [coord[1] for coord in group]
            # A slice near an end may not reach both
            # sides; its extreme lies on the wrong edge
            # and would drag that side's circle away.
            if max(values) - min(values) \
                    < 0.55 * widest_range:
                continue
            side.append(extreme(
                group, key=lambda coord: coord[1]))
        fit = _fit_circle([(coord[0], coord[1])
                           for coord in side])
        if fit is not None and len(side) >= 5:
            # Refit without the points the first circle
            # cannot describe, such as an end corner.
            residuals = [abs(((coord[0] - fit[0]) ** 2
                              + (coord[1] - fit[1]) ** 2)
                             ** 0.5 - fit[2])
                         for coord in side]
            limit = max(0.05 * fit[2],
                        3.0 * _median(residuals))
            kept = [coord for coord, residual
                    in zip(side, residuals)
                    if residual <= limit]
            if len(kept) >= 5:
                refit = _fit_circle(
                    [(coord[0], coord[1]) for coord in kept])
                if refit is not None:
                    fit = refit
        if fit is not None:
            side_centres.append(fit)
    candidates = []
    if side_centres:
        candidates.append((
            sum(fit[0] for fit in side_centres)
            / len(side_centres),
            sum(fit[1] for fit in side_centres)
            / len(side_centres)))
    candidates.extend(
        (0.0, -sign * factor * span_t)
        for factor in (0.25, 0.4, 0.55, 0.75, 1.0, 1.5,
                       2.0))
    centre_t, centre_u = candidates[0]
    best = None
    for candidate in candidates:
        value = objective(*candidate)
        if value is not None and (best is None
                                  or value < best):
            best = value
            centre_t, centre_u = candidate
    if best is None:
        return None
    step = span_t / 8.0
    while step > span_t * 1.0e-5:
        moved = False
        for delta_t, delta_u in (
                (step, 0.0), (-step, 0.0), (0.0, step),
                (0.0, -step), (step, step), (step, -step),
                (-step, step), (-step, -step)):
            candidate = (centre_t + delta_t,
                         centre_u + delta_u)
            value = objective(*candidate)
            if value is not None and value < best - EPS:
                best = value
                centre_t, centre_u = candidate
                moved = True
        if not moved:
            step /= 2.0
    found = slices(centre_t, centre_u)
    if found is None:
        return None
    low, high, mean_angle, turned, result = found
    # The angle must run with the axis, not across it.
    mean_a = sum(turned) / count
    mean_t = sum(coord[0] for coord in coords) / count
    covariance = sum((turned[i] - mean_a)
                     * (coords[i][0] - mean_t)
                     for i in range(count))
    spread_a = sum((angle - mean_a) ** 2 for angle in turned)
    spread_t = sum((coord[0] - mean_t) ** 2
                   for coord in coords)
    if spread_a <= EPS or spread_t <= EPS:
        return None
    if abs(covariance) / (spread_a * spread_t) ** 0.5 < 0.75:
        return None
    # Partial slices at the ends, where an end edge
    # cuts the angular bin, do not carry both sides;
    # drop them and let the Extension overshoot from
    # the last full slice instead of dragging the axis
    # toward one side at the ends.
    median_width = _median([item["width"]
                            for item in result])
    full = [item for item in result
            if item["width"] >= 0.55 * median_width]
    if len(full) >= 5:
        result = full
    mids = [item["mid"] for item in result]
    radius = _median(mids)
    if radius < 0.2 * span_t or radius > 4.0 * span_t:
        return None
    # The slice means must actually agree: a large
    # spread means no single centre bends this form,
    # whatever the search settled on.
    spread_mid = (sum((mid - radius) ** 2 for mid in mids)
                  / len(mids)) ** 0.5
    if spread_mid > 0.12 * median_width + 0.02 * radius:
        return None
    bin_angle = (high - low) / bins
    start = result[0]["angle"] - bin_angle / 2.0
    end = result[-1]["angle"] + bin_angle / 2.0
    if end - start < 0.1:
        return None
    overshoot = extension / radius
    start -= overshoot
    end += overshoot
    sweep = end - start
    steps = max(8, int(math.ceil(sweep / _MAX_TURN)),
                2 * len(result))

    def interpolate(angle, key):
        if angle <= result[0]["angle"]:
            return result[0][key]
        if angle >= result[-1]["angle"]:
            return result[-1][key]
        for first, second in zip(result, result[1:]):
            if first["angle"] <= angle <= second["angle"]:
                span = second["angle"] - first["angle"]
                if span <= EPS:
                    return first[key]
                ratio = (angle - first["angle"]) / span
                return first[key] + ratio \
                    * (second[key] - first[key])
        return result[-1][key]

    points = []
    widths = []
    for index in range(steps + 1):
        angle = start + sweep * index / steps
        mid = interpolate(angle, "mid")
        widths.append(interpolate(angle, "width"))
        across = interpolate(angle, "across")
        absolute = mean_angle + angle
        t = centre_t + mid * math.cos(absolute)
        u = centre_u + mid * math.sin(absolute)
        points.append(tuple(
            centroid[i] + directions[axis][i] * t
            + directions[others[dominant]][i] * u
            + directions[others[1 - dominant]][i] * across
            for i in range(3)))
    # Order the line along the axis direction.
    def along(point):
        return _dot(tuple(point[i] - centroid[i]
                          for i in range(3)),
                    directions[axis])
    if along(points[0]) > along(points[-1]):
        points.reverse()
        widths.reverse()
    return points, widths


def _resample_path(points, widths, step):
    """Path resampled at a near-even arc-length step."""
    if len(points) < 2 or step <= EPS:
        return points, widths
    out = [points[0]]
    out_widths = [widths[0]]
    travelled = 0.0
    target = step
    total = 0.0
    lengths = []
    for start, end in zip(points, points[1:]):
        length = sum((end[i] - start[i]) ** 2
                     for i in range(3)) ** 0.5
        lengths.append(length)
        total += length
    for index, length in enumerate(lengths):
        while length > EPS and travelled + length >= target:
            ratio = (target - travelled) / length
            start, end = points[index], points[index + 1]
            out.append(tuple(
                start[i] + (end[i] - start[i]) * ratio
                for i in range(3)))
            out_widths.append(
                widths[index]
                + (widths[index + 1] - widths[index]) * ratio)
            target += step
        travelled += length
    if sum((points[-1][i] - out[-1][i]) ** 2
           for i in range(3)) ** 0.5 > 0.3 * step:
        out.append(points[-1])
        out_widths.append(widths[-1])
    return out, out_widths


def _path_tangents(points):
    tangents = []
    for index in range(len(points)):
        before = points[max(0, index - 1)]
        after = points[min(len(points) - 1, index + 1)]
        tangent = _unit(tuple(after[i] - before[i]
                              for i in range(3)))
        tangents.append(tangent or (1.0, 0.0, 0.0))
    return tangents


def _raster_midline(unique, centroid, directions, axis,
                    others, dominant, extension,
                    primitives=None):
    """Midline of a composite curve-plus-straight form.

    A form that bends and then runs straight - an arc
    slab continued by a tangent rectangle - has no
    single centre, and slices along the principal axis
    fold over the junction, so slice centroids zigzag
    and a spline through them loops. Instead the
    silhouette of the form in the plane of the bend is
    rasterised from its faces and edges (or, with no
    primitives, from its points), and the centreline
    is the path through that silhouette that stays as
    far from both sides as it can: a shortest path
    whose cost rises sharply near a side. That path
    follows the arc and then the straight with
    continuous tangency at the junction and cannot
    loop, because it never revisits a cell. Each node
    is then recentred on the equidistant average of
    its cross-section - the midpoint between the sides
    across the line - so the drawn line respects
    equidistance, not merely smoothness, and each end
    overshoots along its own end direction, keeping
    the end curvature, so an arc end continues as arc
    and a straight end as straight. Returns
    (points, widths) or None.
    """
    bend = others[dominant]
    across_axis = others[1 - dominant]

    def project(point):
        delta = tuple(point[i] - centroid[i]
                      for i in range(3))
        return (_dot(delta, directions[axis]),
                _dot(delta, directions[bend]),
                _dot(delta, directions[across_axis]))

    coords = [project(point) for point in unique]
    if len(coords) < 12:
        return None
    low_t = min(coord[0] for coord in coords)
    high_t = max(coord[0] for coord in coords)
    low_u = min(coord[1] for coord in coords)
    high_u = max(coord[1] for coord in coords)
    span = max(high_t - low_t, high_u - low_u)
    if span <= EPS:
        return None
    pad = 0.04 * span + EPS
    origin_t, origin_u = low_t - pad, low_u - pad
    cells = 220
    cell = (span + 2.0 * pad) / cells
    width_cells = max(8, int((high_t - low_t + 2.0 * pad)
                             / cell) + 1)
    height_cells = max(8, int((high_u - low_u + 2.0 * pad)
                              / cell) + 1)
    mask = [[False] * width_cells
            for _row in range(height_cells)]

    def mark(t, u):
        i = int((t - origin_t) / cell)
        j = int((u - origin_u) / cell)
        if 0 <= i < width_cells and 0 <= j < height_cells:
            mask[j][i] = True

    def draw_segment(first, second):
        steps = int(max(abs(second[0] - first[0]),
                        abs(second[1] - first[1])) / cell) + 1
        for index in range(steps + 1):
            ratio = index / steps
            mark(first[0] + (second[0] - first[0]) * ratio,
                 first[1] + (second[1] - first[1]) * ratio)

    drew_primitives = False
    for primitive in primitives or []:
        polygon = [project(point)[:2] for point in primitive]
        if len(polygon) >= 3:
            drew_primitives = True
            first_row = max(
                0, int((min(p[1] for p in polygon)
                        - origin_u) / cell))
            last_row = min(
                height_cells - 1,
                int((max(p[1] for p in polygon)
                     - origin_u) / cell))
            for row in range(first_row, last_row + 1):
                u = origin_u + (row + 0.5) * cell
                nodes = []
                for first, second in zip(
                        polygon, polygon[1:] + polygon[:1]):
                    if (first[1] <= u < second[1]) or (
                            second[1] <= u < first[1]):
                        nodes.append(
                            first[0] + (u - first[1])
                            / (second[1] - first[1])
                            * (second[0] - first[0]))
                nodes.sort()
                for index in range(0, len(nodes) - 1, 2):
                    first_col = max(
                        0, int((nodes[index] - origin_t)
                               / cell))
                    last_col = min(
                        width_cells - 1,
                        int((nodes[index + 1] - origin_t)
                            / cell))
                    for col in range(first_col, last_col + 1):
                        mask[row][col] = True
            for first, second in zip(
                    polygon, polygon[1:] + polygon[:1]):
                draw_segment(first, second)
        elif len(polygon) == 2:
            drew_primitives = True
            draw_segment(polygon[0], polygon[1])
        elif polygon:
            mark(polygon[0][0], polygon[0][1])
    if not drew_primitives:
        for coord in coords:
            mark(coord[0], coord[1])
        # Close the gaps between sampled points so the
        # interior can be told from the exterior. The
        # dilation follows the point spacing: boundary
        # points spaced wider than a cell would leak.
        sample = coords[::max(1, len(coords) // 200)]
        spacings = []
        for coord in sample:
            nearest = min(
                (coord[0] - other[0]) ** 2
                + (coord[1] - other[1]) ** 2
                for other in coords if other is not coord)
            spacings.append(nearest ** 0.5)
        spacings.sort()
        spacing = spacings[int(0.85 * (len(spacings) - 1))] \
            if spacings else cell
        rounds = max(2, min(10, int(math.ceil(
            0.6 * spacing / cell))))
        for _round in range(rounds):
            old = [row[:] for row in mask]
            for row in range(height_cells):
                for col in range(width_cells):
                    if old[row][col]:
                        for drow in (-1, 0, 1):
                            for dcol in (-1, 0, 1):
                                if 0 <= row + drow < height_cells \
                                        and 0 <= col + dcol \
                                        < width_cells:
                                    mask[row + drow][
                                        col + dcol] = True
    # Fill enclosed interior: the silhouette is solid
    # even when only its outline was drawn. A concave
    # bay stays empty, as it connects to the exterior.
    exterior = [[False] * width_cells
                for _row in range(height_cells)]
    queue = deque()
    for col in range(width_cells):
        for row in (0, height_cells - 1):
            if not mask[row][col] and not exterior[row][col]:
                exterior[row][col] = True
                queue.append((col, row))
    for row in range(height_cells):
        for col in (0, width_cells - 1):
            if not mask[row][col] and not exterior[row][col]:
                exterior[row][col] = True
                queue.append((col, row))
    while queue:
        col, row = queue.popleft()
        for dcol, drow in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ncol, nrow = col + dcol, row + drow
            if 0 <= ncol < width_cells \
                    and 0 <= nrow < height_cells \
                    and not mask[nrow][ncol] \
                    and not exterior[nrow][ncol]:
                exterior[nrow][ncol] = True
                queue.append((ncol, nrow))
    filled = 0
    for row in range(height_cells):
        for col in range(width_cells):
            if not exterior[row][col]:
                mask[row][col] = True
                filled += 1
    if filled < 40:
        return None
    # Chamfer distance to the nearest side, in cells.
    infinity = 1.0e9
    dist = [[0.0 if not mask[row][col] else infinity
             for col in range(width_cells)]
            for row in range(height_cells)]
    diagonal = 1.41421356
    for row in range(height_cells):
        for col in range(width_cells):
            if dist[row][col] == 0.0:
                continue
            best = dist[row][col]
            for dcol, drow, cost in (
                    (-1, -1, diagonal), (0, -1, 1.0),
                    (1, -1, diagonal), (-1, 0, 1.0)):
                ncol, nrow = col + dcol, row + drow
                if 0 <= ncol < width_cells \
                        and 0 <= nrow < height_cells:
                    best = min(best, dist[nrow][ncol] + cost)
            dist[row][col] = best
    for row in range(height_cells - 1, -1, -1):
        for col in range(width_cells - 1, -1, -1):
            if dist[row][col] == 0.0:
                continue
            best = dist[row][col]
            for dcol, drow, cost in (
                    (1, 1, diagonal), (0, 1, 1.0),
                    (-1, 1, diagonal), (1, 0, 1.0)):
                ncol, nrow = col + dcol, row + drow
                if 0 <= ncol < width_cells \
                        and 0 <= nrow < height_cells:
                    best = min(best, dist[nrow][ncol] + cost)
            dist[row][col] = best

    def shortest(source):
        cost = [[infinity] * width_cells
                for _row in range(height_cells)]
        previous = {}
        cost[source[1]][source[0]] = 0.0
        heap = [(0.0, source)]
        while heap:
            value, (col, row) = heapq.heappop(heap)
            if value > cost[row][col] + 1.0e-9:
                continue
            for dcol, drow in ((1, 0), (-1, 0), (0, 1),
                               (0, -1), (1, 1), (1, -1),
                               (-1, 1), (-1, -1)):
                ncol, nrow = col + dcol, row + drow
                if 0 <= ncol < width_cells \
                        and 0 <= nrow < height_cells \
                        and mask[nrow][ncol]:
                    step = math.hypot(dcol, drow) * (
                        1.0 + 6.0 / (dist[nrow][ncol] + 1.0))
                    new_value = value + step
                    if new_value < cost[nrow][ncol]:
                        cost[nrow][ncol] = new_value
                        previous[(ncol, nrow)] = (col, row)
                        heapq.heappush(
                            heap, (new_value, (ncol, nrow)))
        return cost, previous

    def farthest(cost):
        best = None
        best_value = -1.0
        for row in range(height_cells):
            for col in range(width_cells):
                if mask[row][col] \
                        and cost[row][col] < infinity \
                        and cost[row][col] > best_value:
                    best_value = cost[row][col]
                    best = (col, row)
        return best

    source = max(
        ((col, row) for row in range(height_cells)
         for col in range(width_cells) if mask[row][col]),
        key=lambda item: dist[item[1]][item[0]])
    first_end = farthest(shortest(source)[0])
    if first_end is None:
        return None
    cost, previous = shortest(first_end)
    second_end = farthest(cost)
    if second_end is None or second_end == first_end:
        return None
    cells_path = [second_end]
    while cells_path[-1] != first_end:
        cells_path.append(previous[cells_path[-1]])
    cells_path.reverse()
    if len(cells_path) < 8:
        return None
    across_mid = (min(coord[2] for coord in coords)
                  + max(coord[2] for coord in coords)) / 2.0

    def to_world(t, u, v):
        return tuple(
            centroid[i] + directions[axis][i] * t
            + directions[bend][i] * u
            + directions[across_axis][i] * v
            for i in range(3))

    raw = [to_world(origin_t + (col + 0.5) * cell,
                    origin_u + (row + 0.5) * cell,
                    across_mid)
           for col, row in cells_path]
    raw_widths = [2.0 * dist[row][col] * cell
                  for col, row in cells_path]
    middle = raw_widths[len(raw_widths) // 4:
                        3 * len(raw_widths) // 4] or raw_widths
    median_width = _median(middle)
    if median_width <= EPS:
        return None
    # The path ends in the end corners, running
    # diagonally across the last half width. Trim that
    # approach, where the distance to a side falls
    # short of the full half width, and let the
    # overshoot below replace it along the end
    # direction.
    start_index = 0
    limit = max(1, len(raw) // 3)
    while start_index < limit \
            and raw_widths[start_index] < 0.92 * median_width:
        start_index += 1
    end_index = len(raw) - 1
    while end_index > len(raw) - 1 - limit \
            and raw_widths[end_index] < 0.92 * median_width:
        end_index -= 1
    if end_index - start_index < 6:
        return None
    raw = raw[start_index:end_index + 1]
    raw_widths = raw_widths[start_index:end_index + 1]
    # At a trimmed end the distance to the nearest
    # side is the distance to the end cap, so half the
    # raw width there is how far the node sits from
    # the cap along the line.
    cap_distances = (raw_widths[0] / 2.0,
                     raw_widths[-1] / 2.0)
    step = max(span / 160.0,
               min(median_width / 6.0, span / 24.0))
    nodes, widths = _resample_path(raw, raw_widths, step)
    if len(nodes) < 5:
        return None
    # Recentre each node on the equidistant average of
    # its cross-section, with a light smoothing between
    # rounds so tangency stays continuous through the
    # junction. Smoothing alone would flatten the bend
    # toward its chord; the recentring after it pulls
    # every node back to the same distance from both
    # sides.
    for _round in range(3):
        tangents = _path_tangents(nodes)
        recentred = []
        for index, node in enumerate(nodes):
            tangent = tangents[index]
            radial = _unit(tuple(
                directions[bend][i]
                - _dot(directions[bend], tangent) * tangent[i]
                for i in range(3)))
            point = list(node)
            expected = widths[index] or median_width
            for reference in (radial,
                              directions[across_axis]):
                if reference is None:
                    continue
                values = []
                for other in unique:
                    delta = tuple(other[i] - node[i]
                                  for i in range(3))
                    if abs(_dot(delta, tangent)) \
                            <= 0.9 * step \
                            and abs(_dot(delta, reference)) \
                            <= 0.85 * max(expected,
                                          median_width):
                        values.append(_dot(delta, reference))
                if len(values) >= 2:
                    measured = max(values) - min(values)
                    if 0.35 * median_width <= measured \
                            <= 1.8 * median_width:
                        shift = (min(values)
                                 + max(values)) / 2.0
                        point = [point[i]
                                 + reference[i] * shift
                                 for i in range(3)]
                        if reference is radial:
                            widths[index] = measured
            recentred.append(tuple(point))
        nodes = recentred
        if _round < 2:
            nodes = [nodes[0]] + [
                tuple((nodes[index - 1][i]
                       + 2.0 * nodes[index][i]
                       + nodes[index + 1][i]) / 4.0
                      for i in range(3))
                for index in range(1, len(nodes) - 1)
            ] + [nodes[-1]]
    # No loops: non-neighbour segments must not cross
    # in the plane of the bend.
    flat = [project(node)[:2] for node in nodes]

    def crosses(first, second, third, fourth):
        def side(a, b, c):
            return ((b[0] - a[0]) * (c[1] - a[1])
                    - (b[1] - a[1]) * (c[0] - a[0]))
        return side(first, second, third) \
            * side(first, second, fourth) < 0.0 \
            and side(third, fourth, first) \
            * side(third, fourth, second) < 0.0

    for first in range(len(flat) - 1):
        for second in range(first + 2, len(flat) - 1):
            if crosses(flat[first], flat[first + 1],
                       flat[second], flat[second + 1]):
                return None
    # Densify with a Catmull-Rom spline through the
    # equidistant nodes, unsmoothed, so the tangent
    # turns in small near-equal steps.
    phantom_start = tuple(2.0 * nodes[0][i] - nodes[1][i]
                          for i in range(3))
    phantom_end = tuple(2.0 * nodes[-1][i] - nodes[-2][i]
                        for i in range(3))
    control = [phantom_start] + list(nodes) + [phantom_end]
    subdivisions = 4
    points = []
    point_widths = []
    for index in range(1, len(control) - 2):
        p0, p1 = control[index - 1], control[index]
        p2, p3 = control[index + 1], control[index + 2]
        for sub in range(subdivisions):
            ratio = sub / subdivisions
            ratio2, ratio3 = ratio * ratio, ratio ** 3
            points.append(tuple(
                0.5 * ((2.0 * p1[i])
                       + (-p0[i] + p2[i]) * ratio
                       + (2.0 * p0[i] - 5.0 * p1[i]
                          + 4.0 * p2[i] - p3[i]) * ratio2
                       + (-p0[i] + 3.0 * p1[i]
                          - 3.0 * p2[i] + p3[i]) * ratio3)
                for i in range(3)))
            point_widths.append(
                widths[index - 1]
                + (widths[index] - widths[index - 1]) * ratio)
    points.append(nodes[-1])
    point_widths.append(widths[-1])
    # Overshoot each end along its own end direction,
    # keeping the end curvature: the trimmed approach
    # to the end cap is measured from the form, then
    # the Extension is added past the cap.
    plane_normal = _unit(_cross(directions[axis],
                                directions[bend]))
    for at_start in (True, False):
        if at_start:
            node = nodes[0]
            neighbour = nodes[min(3, len(nodes) - 1)]
            following = nodes[min(6, len(nodes) - 1)]
        else:
            node = nodes[-1]
            neighbour = nodes[max(0, len(nodes) - 4)]
            following = nodes[max(0, len(nodes) - 7)]
        outward = _unit(tuple(node[i] - neighbour[i]
                              for i in range(3)))
        if outward is None:
            continue
        inward = _unit(tuple(neighbour[i] - following[i]
                             for i in range(3)))
        curvature = 0.0
        if inward is not None and plane_normal is not None:
            # Signed turn per unit length near the end,
            # in the plane of the bend.
            turn = math.atan2(
                _dot(_cross(inward, outward), plane_normal),
                max(-1.0, min(1.0, _dot(inward, outward))))
            segment = sum((node[i] - neighbour[i]) ** 2
                          for i in range(3)) ** 0.5
            if segment > EPS:
                curvature = turn / segment
                # An end radius tighter than the width
                # is reading noise, not the form.
                end_width = widths[0] if at_start \
                    else widths[-1]
                if end_width > EPS:
                    limit = 1.5 / end_width
                    curvature = max(-limit,
                                    min(limit, curvature))
        width = widths[0] if at_start else widths[-1]
        # Distance from the node to the end cap along
        # the line, read from form points near the
        # centreline: a corner projecting farther along
        # the tangent is not the cap centre, so points
        # far across the width do not count.
        radial_end = _unit(tuple(
            directions[bend][i]
            - _dot(directions[bend], outward) * outward[i]
            for i in range(3)))
        cap = None
        for other in unique:
            delta = tuple(other[i] - node[i] for i in range(3))
            along = _dot(delta, outward)
            if not -width <= along <= 1.5 * width:
                continue
            if radial_end is not None and abs(
                    _dot(delta, radial_end)) > 0.18 * width:
                continue
            cap = along if cap is None else max(cap, along)
        if cap is None:
            cap = cap_distances[0] if at_start \
                else cap_distances[1]
        cap = max(0.0, min(cap, 0.75 * width))
        distance = cap + extension
        if distance <= EPS:
            continue
        extra = []
        extra_widths = []
        position = list(node)
        direction = list(outward)
        travelled = 0.0
        ds = max(step / 4.0, distance / 48.0)
        while travelled < distance - EPS:
            move = min(ds, distance - travelled)
            if plane_normal is not None and curvature:
                angle = curvature * move
                turned = _cross(plane_normal, direction)
                direction = [
                    direction[i] * math.cos(angle)
                    + turned[i] * math.sin(angle)
                    for i in range(3)]
                unit = _unit(tuple(direction))
                if unit is not None:
                    direction = list(unit)
            position = [position[i] + direction[i] * move
                        for i in range(3)]
            extra.append(tuple(position))
            extra_widths.append(width)
            travelled += move
        if at_start:
            points = extra[::-1] + points
            point_widths = extra_widths[::-1] + point_widths
        else:
            points = points + extra
            point_widths = point_widths + extra_widths
    # Order the line along the axis direction.
    def along(point):
        return _dot(tuple(point[i] - centroid[i]
                          for i in range(3)),
                    directions[axis])
    if along(points[0]) > along(points[-1]):
        points.reverse()
        point_widths.reverse()
    return points, point_widths


def _spline_axis(line, extension):
    """Smooth spline through the midline, densely drawn.

    For a bend no single arc describes, as in an
    S-curve: a Catmull-Rom spline through the slice
    centroids, subdivided until the tangent turns by
    no more than the small step a curve is read by,
    and extended past both ends along the end
    tangents of the spline itself, so there is no
    kink where the overshoot begins.
    """
    if len(line) < 3:
        return None
    phantom_start = tuple(2.0 * line[0][i] - line[1][i]
                          for i in range(3))
    phantom_end = tuple(2.0 * line[-1][i] - line[-2][i]
                        for i in range(3))
    control = [phantom_start] + list(line) + [phantom_end]

    def sample(subdivisions):
        points = []
        for index in range(1, len(control) - 2):
            p0, p1 = control[index - 1], control[index]
            p2, p3 = control[index + 1], control[index + 2]
            for step in range(subdivisions):
                t = step / subdivisions
                t2, t3 = t * t, t * t * t
                points.append(tuple(
                    0.5 * ((2.0 * p1[i])
                           + (-p0[i] + p2[i]) * t
                           + (2.0 * p0[i] - 5.0 * p1[i]
                              + 4.0 * p2[i] - p3[i]) * t2
                           + (-p0[i] + 3.0 * p1[i]
                              - 3.0 * p2[i] + p3[i]) * t3)
                    for i in range(3)))
        points.append(line[-1])
        return points

    def worst_turn(points):
        worst = 0.0
        for a, b, c in zip(points, points[1:], points[2:]):
            first = _unit(tuple(b[i] - a[i]
                                for i in range(3)))
            second = _unit(tuple(c[i] - b[i]
                                 for i in range(3)))
            if first is None or second is None:
                continue
            cosine = max(-1.0, min(1.0,
                                   _dot(first, second)))
            worst = max(worst, math.acos(cosine))
        return worst

    subdivisions = 4
    points = sample(subdivisions)
    while worst_turn(points) > _MAX_TURN \
            and subdivisions < 32:
        subdivisions *= 2
        points = sample(subdivisions)
    # Overshoot along the spline end tangents; half a
    # slice is added back, as in the arc case.
    segment = sum((line[1][i] - line[0][i]) ** 2
                  for i in range(3)) ** 0.5
    last = sum((line[-1][i] - line[-2][i]) ** 2
               for i in range(3)) ** 0.5
    start_tangent = _unit(tuple(line[1][i] - line[0][i]
                                for i in range(3)))
    end_tangent = _unit(tuple(line[-1][i] - line[-2][i]
                              for i in range(3)))
    if start_tangent is None or end_tangent is None:
        return points
    start = tuple(line[0][i] - start_tangent[i]
                  * (extension + segment / 2.0)
                  for i in range(3))
    end = tuple(line[-1][i] + end_tangent[i]
                * (extension + last / 2.0)
                for i in range(3))
    return [start] + points + [end]


def _max_turn(points):
    worst = 0.0
    for first, second, third in zip(
            points, points[1:], points[2:]):
        one = _unit(tuple(second[i] - first[i]
                          for i in range(3)))
        two = _unit(tuple(third[i] - second[i]
                          for i in range(3)))
        if one is None or two is None:
            continue
        cosine = max(-1.0, min(1.0, _dot(one, two)))
        worst = max(worst, math.acos(cosine))
    return worst



def _primitive_normal(primitive):
    """Newell normal of a face primitive, or None."""
    if len(primitive) < 3:
        return None
    nx = ny = nz = 0.0
    for start, end in zip(primitive,
                          primitive[1:] + primitive[:1]):
        nx += (start[1] - end[1]) * (start[2] + end[2])
        ny += (start[2] - end[2]) * (start[0] + end[0])
        nz += (start[0] - end[0]) * (start[1] + end[1])
    return _unit((nx, ny, nz))


def _primitive_edges(primitives):
    """Unique edges of the primitives, diagonals removed.

    An edge shared by two coplanar faces is the
    diagonal of a triangulated quad, not a side of
    the form. Reading it as a side biases every
    length-weighted reading - frame, centre, slice
    centroids - toward the diagonal, which is how a
    rotated box got a frame off its sides and a
    hexagonal prism a wandering axis. Such edges are
    dropped; real edges, shared by faces at an angle
    or bounding the form, are kept.
    """
    found = {}
    order = []
    for primitive in primitives or []:
        if len(primitive) < 2:
            continue
        normal = _primitive_normal(primitive)
        pairs = list(zip(primitive, primitive[1:]))
        if len(primitive) >= 3:
            pairs.append((primitive[-1], primitive[0]))
        for start, end in pairs:
            key = tuple(sorted((
                tuple(round(float(start[i]), 7)
                      for i in range(3)),
                tuple(round(float(end[i]), 7)
                      for i in range(3)))))
            if key not in found:
                found[key] = [start, end, []]
                order.append(key)
            if normal is not None:
                found[key][2].append(normal)
    edges = []
    for key in order:
        start, end, normals = found[key]
        if len(normals) >= 2 and all(
                abs(_dot(normals[0], other)) > 0.9995
                for other in normals[1:]):
            continue
        length = sum((end[i] - start[i]) ** 2
                     for i in range(3)) ** 0.5
        if length > EPS:
            edges.append((start, end, length))
    return edges


def _direction_clusters(items):
    """Length/area weighted direction clusters.

    ``items`` is (direction, weight) pairs; directions
    within eight degrees, either way round, are one
    cluster. Returns [(direction, weight)] heaviest
    first.
    """
    clusters = []
    for direction, weight in sorted(
            items, key=lambda item: -item[1]):
        placed = False
        for cluster in clusters:
            if abs(_dot(direction, cluster[0])) \
                    > 0.990:
                # Keep the heaviest member's direction
                # exactly: averaging in a near-parallel
                # arc facet tilts a side direction off
                # the side it names.
                cluster[1] += weight
                placed = True
                break
        if not placed:
            clusters.append([direction, weight])
    clusters.sort(key=lambda cluster: -cluster[1])
    return [(cluster[0], cluster[1])
            for cluster in clusters]



def _direction_support(primitives):
    """Combined edge/normal support per direction.

    Returns [(direction, share)] where share is the
    direction's fraction of total edge length plus its
    fraction of total face area. A side direction of
    the form scores in both pools; a diagonal across
    a face, or a tangent of a curve, scores in one
    pool only and weakly.
    """
    pools = []
    edge_items = []
    total_edge = 0.0
    for start, end, length in _primitive_edges(primitives):
        direction = _unit(tuple(end[i] - start[i]
                                for i in range(3)))
        if direction is not None:
            edge_items.append((direction, length))
            total_edge += length
    if total_edge > EPS:
        pools.append((_direction_clusters(edge_items),
                      total_edge))
    normal_items = []
    total_normal = 0.0
    for primitive in primitives or []:
        normal = _primitive_normal(primitive)
        if normal is None:
            continue
        area = 0.0
        for index in range(1, len(primitive) - 1):
            first = tuple(primitive[index][i]
                          - primitive[0][i]
                          for i in range(3))
            second = tuple(primitive[index + 1][i]
                           - primitive[0][i]
                           for i in range(3))
            cross = _cross(first, second)
            area += 0.5 * _dot(cross, cross) ** 0.5
        if area > EPS:
            normal_items.append((normal, area))
            total_normal += area
    if total_normal > EPS:
        pools.append((_direction_clusters(normal_items),
                      total_normal))
    combined = []
    for clusters, total in pools:
        for direction, weight in clusters:
            share = weight / total
            for entry in combined:
                if abs(_dot(direction, entry[0])) > 0.990:
                    entry[1] += share
                    break
            else:
                combined.append([direction, share])
    return [(entry[0], entry[1]) for entry in combined]


def _snap_frame(directions, primitives):
    """Snap the principal frame to the form's own sides.

    Principal axes of a point cloud are pulled by
    sampling density: a pyramid's frame lands on its
    base diagonal, a cone's tilts off its symmetry
    axis, a wedge's cuts across its faces. The sides
    themselves are unambiguous - long parallel edges
    and large flat faces repeat one direction - so
    where a heavy cluster of edge directions, or of
    face normals, lies near a principal axis, that
    cluster direction is the axis. Curved forms have
    no heavy cluster near the chord and keep the
    principal frame, so an arc still gets the axes
    of its overall form.
    """
    if not primitives:
        return directions
    combined = _direction_support(primitives)
    candidates = [(entry[0], entry[1])
                  for entry in combined
                  if entry[1] >= 0.08]
    best_triad = None
    for i in range(len(candidates)):
        for j in range(len(candidates)):
            if j == i or abs(_dot(candidates[i][0],
                                  candidates[j][0])) > 0.2:
                continue
            for k in range(len(candidates)):
                if k in (i, j):
                    continue
                if abs(_dot(candidates[i][0],
                            candidates[k][0])) > 0.2 or \
                        abs(_dot(candidates[j][0],
                                 candidates[k][0])) > 0.2:
                    continue
                triad = [candidates[i], candidates[j],
                         candidates[k]]
                alignments = [abs(_dot(triad[axis][0],
                                       directions[axis]))
                              for axis in range(3)]
                if min(alignments) < 0.82:
                    continue
                score = sum(entry[1] for entry in triad) \
                    + 0.3 * sum(alignments)
                if best_triad is None \
                        or score > best_triad[0]:
                    best_triad = (score, triad)
    if best_triad is not None:
        triad = []
        for axis in range(3):
            direction = best_triad[1][axis][0]
            if _dot(direction, directions[axis]) < 0.0:
                direction = tuple(-component
                                  for component in direction)
            triad.append(direction)
        first, second = triad[0], triad[1]
    else:
        def snapped(axis):
            best = None
            for direction, share in combined:
                if share < 0.16:
                    continue
                alignment = abs(_dot(direction,
                                     directions[axis]))
                if alignment < 0.80:
                    continue
                score = alignment * share
                if best is None or score > best[0]:
                    sign = 1.0 if _dot(
                        direction, directions[axis]) >= 0 \
                        else -1.0
                    best = (score, tuple(
                        sign * component
                        for component in direction))
            return best[1] if best is not None else None

        first = snapped(0) or directions[0]
        second = snapped(1) or directions[1]
    # Orthonormalise around the longitudinal axis.
    second = _unit(tuple(
        second[i] - _dot(second, first) * first[i]
        for i in range(3)))
    if second is None:
        second = _unit(tuple(
            directions[1][i]
            - _dot(directions[1], first) * first[i]
            for i in range(3)))
    if second is None:
        return directions
    third = _cross(first, second)
    if _dot(third, directions[2]) < 0.0:
        third = tuple(-component for component in third)
        second = tuple(-component for component in second)
    return [first, second, third]


def _densified_points(unique, primitives):
    """Form points sampled along every primitive edge.

    A straight run of a form is known only by its
    corner vertices - a rectangle side contributes
    two points however long it is - while a curve
    contributes a vertex per facet. Read as a bare
    point cloud, the straight run is nearly invisible
    beside the curve: slices and cross-sections near
    it are dragged by the curve's points, and the
    axis deviates toward one side in the straight
    run or stops at the curve. Sampling each edge of
    each face and loose edge along its length gives
    every side of the form a say in proportion to
    its length, so the straight sides are read as
    the straight run they are. The total is capped
    by widening the step, so a dense mesh stays
    cheap to read.
    """
    if not primitives:
        return unique
    low, high = bounds_of(unique)
    diagonal = sum((high[i] - low[i]) ** 2
                   for i in range(3)) ** 0.5
    if diagonal <= EPS:
        return unique
    edges = _primitive_edges(primitives)
    total = sum(length for _s, _e, length in edges)
    if not edges:
        return unique
    step = diagonal / 400.0
    if total / step > 4000.0:
        step = total / 4000.0
    points = list(unique)
    for start, end, length in edges:
        count = int(length / step)
        for index in range(1, count):
            ratio = index / count
            points.append(tuple(
                start[i] + (end[i] - start[i]) * ratio
                for i in range(3)))
    return _unique(points)


def _seat_straight_runs(points, widths, primitives,
                        extension):
    """Seat straight runs exactly on their offset line.

    Where the form runs straight - known by a pair of
    long parallel sides - the axis there is not a
    traced approximation: it is the offset midline of
    those sides, equidistant from both, collinear
    along the whole run, extending through the piece
    and overshooting the end cap by the Extension.
    The curved part of a combination axis meets that
    straight segment at their intersection, the miter
    point of the two offset lines, even where the
    straight run joins the curve at a kink rather
    than tangentially. A traced midline can drift
    toward one side near such a junction, where the
    cross-sections still carry the curve; seating
    replaces the drifted run with the calculated
    line. Candidates are scored by how closely the
    traced line already follows them, so for a solid
    slab the pair of sides whose midline runs through
    the thickness wins over a pair on one face.
    """
    if not primitives or len(points) < 3 or not widths:
        return points, widths
    width = _median(widths)
    if width <= EPS:
        return points, widths
    segments = []
    for start, end, length in _primitive_edges(primitives):
        if length >= 0.85 * width:
            direction = _unit(tuple(
                end[i] - start[i] for i in range(3)))
            if direction is not None:
                segments.append((start, end, direction,
                                 length))
    candidates = []
    for first in range(len(segments)):
        for second in range(first + 1, len(segments)):
            a_start, a_end, a_dir, a_len = segments[first]
            b_start, b_end, b_dir, b_len = segments[second]
            if abs(_dot(a_dir, b_dir)) < 0.999:
                continue
            direction = a_dir
            if _dot(direction, b_dir) < 0.0:
                b_dir = tuple(-c for c in b_dir)
            # Separation of the two side lines, measured
            # across the direction.
            between = tuple(b_start[i] - a_start[i]
                            for i in range(3))
            along_between = _dot(between, direction)
            across = tuple(between[i]
                           - direction[i] * along_between
                           for i in range(3))
            separation = _dot(across, across) ** 0.5
            if separation < 0.7 * width \
                    or separation > 1.3 * width:
                continue
            # The offset midline of the pair.
            origin = tuple(
                a_start[i] + across[i] / 2.0
                for i in range(3))
            a_span = sorted((_dot(tuple(a_start[i]
                                        - origin[i]
                                        for i in range(3)),
                                  direction),
                             _dot(tuple(a_end[i] - origin[i]
                                        for i in range(3)),
                                  direction)))
            b_span = sorted((_dot(tuple(b_start[i]
                                        - origin[i]
                                        for i in range(3)),
                                  direction),
                             _dot(tuple(b_end[i] - origin[i]
                                        for i in range(3)),
                                  direction)))
            overlap = (max(a_span[0], b_span[0]),
                       min(a_span[1], b_span[1]))
            if overlap[1] - overlap[0] < 0.85 * width:
                continue
            candidates.append((origin, direction, overlap,
                               separation))
    # Seat the best-fitting straight run, then look
    # again: a form may run straight at both ends.
    for _round in range(4):
        cumulative = [0.0]
        for start, end in zip(points, points[1:]):
            cumulative.append(cumulative[-1] + sum(
                (end[i] - start[i]) ** 2
                for i in range(3)) ** 0.5)
        best = None
        for origin, direction, overlap, separation \
                in candidates:
            measures = []
            for point in points:
                delta = tuple(point[i] - origin[i]
                              for i in range(3))
                along = _dot(delta, direction)
                distance = sum(
                    (delta[i] - direction[i] * along) ** 2
                    for i in range(3)) ** 0.5
                measures.append((along, distance))
            # Longest run of the traced line following
            # this offset line, inside the side overlap
            # (the overshoot past the cap may leave it).
            # "Following" must be close: where a curve
            # joins the straight run at a kink, the
            # curved offset stays within a third of the
            # width of the straight offset line for a
            # long stretch before the junction, and
            # reading that stretch as part of the
            # straight run seats the whole curve tail
            # onto the line, deleting it and throwing
            # the miter far away where the arriving
            # segment is nearly parallel to the line.
            # The traced straight run itself sits on
            # the offset line to a small fraction of
            # the width, so a tight band separates it
            # from the approaching curve.
            runs = []
            start_index = None
            for index, (along, distance) \
                    in enumerate(measures):
                near = distance <= 0.15 * width and \
                    overlap[0] - width <= along \
                    <= overlap[1] + width
                if near and start_index is None:
                    start_index = index
                if not near and start_index is not None:
                    runs.append((start_index, index - 1))
                    start_index = None
            if start_index is not None:
                runs.append((start_index,
                             len(measures) - 1))
            for run_start, run_end in runs:
                if run_end - run_start < 1:
                    continue
                alongs = [measures[index][0]
                          for index in range(run_start,
                                             run_end + 1)]
                span = max(alongs) - min(alongs)
                # A terminal straight run may only be
                # followed briefly before the traced line
                # drifts toward a side in the overshoot;
                # the candidate sides themselves, running
                # to the end cap, are the evidence. A run
                # in the middle of the line needs the
                # full span, so an approaching curve is
                # not seated onto the line.
                terminal = cumulative[run_start] \
                    <= 1.2 * width or \
                    cumulative[-1] - cumulative[run_end] \
                    <= 1.2 * width
                if span < (0.35 if terminal else 0.85) \
                        * width:
                    continue
                # The run must travel along the line,
                # not cross it.
                travel = tuple(
                    points[run_end][i]
                    - points[run_start][i]
                    for i in range(3))
                travel_dir = _unit(travel)
                if travel_dir is None or abs(
                        _dot(travel_dir, direction)) < (
                        0.75 if terminal else 0.85):
                    continue
                mean_distance = sum(
                    measures[index][1]
                    for index in range(run_start,
                                       run_end + 1)) \
                    / (run_end - run_start + 1)
                score = (span, -mean_distance)
                if best is None or score > best[0]:
                    best = (score, origin, direction,
                            overlap, separation,
                            run_start, run_end, measures)
        if best is None:
            break
        (_score, origin, direction, overlap, separation,
         run_start, run_end, measures) = best

        def on_line(along):
            return tuple(origin[i] + direction[i] * along
                         for i in range(3))

        def miter(neighbour, run_point):
            # Intersection of the offset line with the
            # traced segment arriving at the run: the
            # point of the offset line closest to that
            # segment, where the two offset lines meet.
            step = tuple(run_point[i] - neighbour[i]
                         for i in range(3))
            # Closest points of the two lines.
            w0 = tuple(neighbour[i] - origin[i]
                       for i in range(3))
            a = _dot(step, step)
            b = _dot(step, direction)
            c = _dot(step, w0)
            d = _dot(direction, w0)
            denom = a - b * b
            if abs(denom) <= EPS:
                return on_line(measures[
                    run_start if neighbour is points[
                        max(0, run_start - 1)]
                    else run_end][0])
            along = (a * d - b * c) / denom
            # A segment arriving nearly parallel to
            # the offset line meets it arbitrarily
            # far away; that intersection is not the
            # miter of the two offsets. The junction
            # belongs near the run it joins, inside
            # the side overlap widened by the width,
            # so a far intersection falls back to the
            # projection of the run point itself.
            run_along = _dot(tuple(
                run_point[i] - origin[i]
                for i in range(3)), direction)
            if not overlap[0] - width <= along \
                    <= overlap[1] + width \
                    or abs(along - run_along) > 1.5 * width:
                along = run_along
            return on_line(along)

        # A run that stops a short tail short of an
        # end is still the terminal run: the traced
        # overshoot past the end cap can bend away
        # from the offset line (end curvature read
        # from the junction), leaving the band before
        # the last point. Keeping that tail would
        # leave the deviation seating exists to
        # remove, past the cap, so a short tail is
        # replaced by the terminal overshoot on the
        # offset line itself. A long remainder is a
        # real continuation of the form and is kept.
        def _tail_length(first, last):
            return sum(
                sum((points[index + 1][i]
                     - points[index][i]) ** 2
                    for i in range(3)) ** 0.5
                for index in range(first, last))
        terminal_start = run_start == 0 or \
            _tail_length(0, run_start) <= 1.2 * width
        terminal_end = run_end == len(points) - 1 or \
            _tail_length(run_end, len(points) - 1) \
            <= 1.2 * width
        new_points = []
        new_widths = []
        if not terminal_start:
            new_points.extend(points[:run_start])
            new_widths.extend(widths[:run_start])
            junction = miter(points[run_start - 1],
                             points[run_start])
            new_points.append(junction)
            new_widths.append(separation)
        else:
            # Terminal run: overshoot the end cap on
            # the terminal side by the Extension,
            # along the offset line itself.
            alongs = [measure[0] for measure in measures]
            if alongs[0] <= alongs[-1]:
                terminal = overlap[0] - extension
            else:
                terminal = overlap[1] + extension
            new_points.append(on_line(terminal))
            new_widths.append(separation)
        if not terminal_end:
            junction = miter(points[run_end + 1],
                             points[run_end])
            if not new_points or sum(
                    (junction[i] - new_points[-1][i]) ** 2
                    for i in range(3)) > EPS:
                new_points.append(junction)
                new_widths.append(separation)
            new_points.extend(points[run_end + 1:])
            new_widths.extend(widths[run_end + 1:])
        else:
            alongs = [measure[0] for measure in measures]
            if alongs[-1] >= alongs[0]:
                terminal = overlap[1] + extension
            else:
                terminal = overlap[0] - extension
            end_point = on_line(terminal)
            if sum((end_point[i] - new_points[-1][i]) ** 2
                   for i in range(3)) > EPS:
                new_points.append(end_point)
                new_widths.append(separation)
        if len(new_points) < 2:
            break
        # Stop when seating no longer changes the line:
        # an already seated run is its own best fit.
        unchanged = len(new_points) == len(points) and all(
            sum((new[i] - old[i]) ** 2 for i in range(3))
            <= 1.0e-12
            for new, old in zip(new_points, points))
        points, widths = new_points, new_widths
        if unchanged:
            break
    return points, widths


def _curved_axis_data(unique, centroid, directions, spans,
                      axis, extension, primitives=None):
    """Curved axis polyline, or None when not curved.

    A curve in the plane of the axis shows up as slice
    centroids that leave the best straight line through
    them - a linear drift alone, as in a tapered form,
    is not curvature. When the largest residual is a
    real share of the span, the axis is the equidistant
    offset average of the form - at the same distance
    from both sides along its whole length, as the
    meeting line of two offsets is - drawn as a smooth
    arc or spline sampled in small tangent steps and
    overshooting both ends by the Extension, so it
    reads as a curved inset, not broken lines. The same detection runs for every axis,
    so a form curved across its width or height gets a
    curved transverse or sagittal line as well; the
    longitudinal line is the usual case. Returns
    (points, widths, bend_axis): the width across the
    bend at each point, and which of the other axes
    the bend runs across, so station lines and offset
    longitudinal lines can be placed from the same
    midline.
    """
    direction = directions[axis]
    low, high = spans[axis]
    span = high - low
    slices = _slice_centroids(unique, centroid, direction,
                              low, high)
    if len(slices) < 5:
        return None
    # Coordinates of each slice centroid in the frame:
    # t along the axis, u and v across it.
    others = [index for index in range(3) if index != axis]
    coords = []
    for point in slices:
        delta = tuple(point[i] - centroid[i]
                      for i in range(3))
        coords.append((_dot(delta, direction),
                       _dot(delta, directions[others[0]]),
                       _dot(delta, directions[others[1]])))
    # Best straight line u(t), v(t) by least squares;
    # curvature is the residual away from it.
    count = len(coords)
    mean_t = sum(coord[0] for coord in coords) / count
    denom = sum((coord[0] - mean_t) ** 2 for coord in coords)
    if denom <= EPS:
        return None
    residuals = [0.0, 0.0]
    for cross in (1, 2):
        mean_c = sum(coord[cross] for coord in coords) / count
        slope = sum((coord[0] - mean_t)
                    * (coord[cross] - mean_c)
                    for coord in coords) / denom
        for coord in coords:
            fitted = mean_c + slope * (coord[0] - mean_t)
            residuals[cross - 1] = max(
                residuals[cross - 1],
                abs(coord[cross] - fitted))
    if max(residuals) <= max(0.015 * span, 1.0e-6):
        return None
    # The equidistant offset average, calculated, not
    # smoothed: when one centre bends the form, each
    # angular slice contributes the mean of its inner
    # and outer radii, so the axis stays at the same
    # distance from both sides along the whole length.
    # Smoothing slice centroids instead would flatten
    # the middle of the bend toward its chord, the way
    # a smoothed line is no longer an offset. When no
    # single centre describes the form, re-slice across
    # the midline itself and take the same offset
    # average in each slice - the midpoint between the
    # sides across the line - then draw a spline
    # through those equidistant points, unsmoothed.
    dominant = 0 if residuals[0] >= residuals[1] else 1
    bend_axis = others[dominant]
    # Parsimony: a straight axis is preferred, and a
    # curved one must earn its place. Slice centroids
    # also wander on a tapered form - a cone, a
    # pyramid, a wedge, a triangular prism - where
    # the cross-section shrinks along the axis and
    # its centroid drifts, but the axis of such a form
    # is the straight symmetry line through its
    # centre. A bent form, by contrast, keeps its
    # thickness across the bend: an arc slab, a curved
    # tube and an S all measure the same across the
    # bend from end to end. So the width across the
    # bend is measured slice by slice, and where it
    # collapses toward one end the form is tapered,
    # not bent, and the straight axis stands. A flat
    # composite in its own plane - an L, whose arms
    # are straight runs - is the exception: there the
    # midline is read segment by segment below and
    # simplified to its straight arms.
    bend_widths = []
    bins = 13
    for index in range(bins):
        low_t = low + span * index / bins
        high_t = low + span * (index + 1) / bins
        values = []
        for point in unique:
            delta = tuple(point[i] - centroid[i]
                          for i in range(3))
            if low_t <= _dot(delta, direction) <= high_t:
                values.append(_dot(
                    delta, directions[bend_axis]))
        if len(values) >= 2:
            bend_widths.append(max(values) - min(values))
    extents = [spans[index][1] - spans[index][0]
               for index in range(3)]
    flat_composite = axis == 0 and bend_axis == 1 and \
        extents[2] <= 0.35 * max(extents[1], EPS)
    if bend_widths and not flat_composite:
        ordered = sorted(bend_widths)
        typical = ordered[len(ordered) // 2]
        if typical > EPS and \
                ordered[0] < 0.45 * typical:
            return None
    if axis != 0 and bend_axis == 0:
        # Drift along the longitudinal direction while
        # slicing across the width or thickness is the
        # plan shape of the form - a semicircular end,
        # a taper - not a bend of this axis. A D-shaped
        # slab, for example, has slice centroids that
        # wander along its length as the round end
        # narrows, and reading that as curvature turned
        # the transverse and sagittal lines into copies
        # of the longitudinal midline. Those axes stay
        # straight through the centre; a form that
        # really bends in plan is read by the
        # longitudinal axis, and its transverse line is
        # the radial station segment placed from there.
        return None
    result = _equidistant_arc_axis(
        unique, centroid, directions, axis, others,
        dominant, extension)
    if result is not None and _max_turn(result[0]) \
            > math.radians(12.0):
        result = None
    if result is None:
        # No single centre bends this form: a curve
        # continued by a straight run, or an S. Slices
        # along the principal axis fold over such a
        # junction and their centroids zigzag, so the
        # midline is traced through the silhouette
        # instead, equidistant at every node.
        result = _raster_midline(
            unique, centroid, directions, axis, others,
            dominant, extension, primitives)
    if result is None:
        line = list(slices)
        line_widths = []
        cross = [directions[others[0]],
                 directions[others[1]]]
        for _round in range(4):
            refined = _reslice(unique, line, cross)
            if refined is None:
                break
            line, line_widths = refined
        polyline = _spline_axis(line, extension)
        if polyline is None or _max_turn(polyline) \
                > math.radians(25.0):
            # A looping or kinked line is worse than
            # the straight axis; never draw it.
            return None
        width = _median(line_widths) if line_widths \
            else spans[bend_axis][1] - spans[bend_axis][0]
        result = (polyline, [width] * len(polyline))
    polyline, widths = result
    cleaned = [polyline[0]]
    cleaned_widths = [widths[0]]
    for point, width in zip(polyline[1:], widths[1:]):
        if sum((point[i] - cleaned[-1][i]) ** 2
               for i in range(3)) > EPS:
            cleaned.append(point)
            cleaned_widths.append(width)
    if len(cleaned) < 3:
        return None
    # A straight run of the form is seated exactly on
    # the offset midline of its parallel sides,
    # extending through the piece past the end cap,
    # meeting the curved segment at their miter
    # intersection - never drifting toward one side
    # at the junction or stopping at the curve.
    cleaned, cleaned_widths = _seat_straight_runs(
        cleaned, cleaned_widths, primitives, extension)
    if len(cleaned) < 2:
        return None
    # Seating a straight run inserts its miter point
    # into a traced line that may already have passed
    # the junction, leaving a short spike back along
    # itself at the meeting of curve and straight, or
    # of the two arms of an L. A point that turns the
    # line back sharply over short segments is that
    # spike, not form: remove it. A real corner, where
    # long straight arms meet, keeps its point.
    spike_width = _median(cleaned_widths) \
        if cleaned_widths else 0.0
    changed = True
    while changed and len(cleaned) > 2:
        changed = False
        for index in range(1, len(cleaned) - 1):
            first = tuple(cleaned[index][i]
                          - cleaned[index - 1][i]
                          for i in range(3))
            second = tuple(cleaned[index + 1][i]
                           - cleaned[index][i]
                           for i in range(3))
            first_len = _dot(first, first) ** 0.5
            second_len = _dot(second, second) ** 0.5
            if first_len <= EPS or second_len <= EPS:
                del cleaned[index]
                del cleaned_widths[index]
                changed = True
                break
            cosine = _dot(first, second) \
                / (first_len * second_len)
            if cosine < 0.5 and \
                    max(first_len, second_len) \
                    < 0.6 * spike_width:
                del cleaned[index]
                del cleaned_widths[index]
                changed = True
                break
    # A composite of two straight arms - an L - is
    # two straight axis segments meeting at their
    # intersection, not a traced line rounding the
    # corner with a hook at one end. The arms are
    # known by the form itself: two side directions
    # with heavy edge/normal support, at an angle to
    # each other. Each arm line is offset to the
    # median of the traced points running that way,
    # the axis is the two lines meeting at their
    # intersection, overshooting each arm end by the
    # Extension. A curved form has no two such
    # directions - an S's tangent clusters are weak -
    # and keeps its curve.
    if len(cleaned) >= 8 and spike_width > EPS \
            and primitives:
        plane_normal = directions[others[1 - dominant]]
        support = [(direction, share)
                   for direction, share
                   in _direction_support(primitives)
                   if share >= 0.45 and abs(_dot(
                       direction, plane_normal)) < 0.2]
        support.sort(key=lambda entry: -entry[1])
        arms = None
        for first in range(len(support)):
            for second in range(first + 1, len(support)):
                if abs(_dot(support[first][0],
                            support[second][0])) < 0.77:
                    arms = (support[first][0],
                            support[second][0])
                    break
            if arms is not None:
                break
        if arms is not None:
            lines = []
            for arm_dir in arms:
                offsets = []
                for start, end in zip(cleaned,
                                      cleaned[1:]):
                    step = tuple(end[i] - start[i]
                                 for i in range(3))
                    length = _dot(step, step) ** 0.5
                    if length <= EPS or abs(
                            _dot(step, arm_dir)) \
                            < 0.85 * length:
                        continue
                    middle = tuple(
                        (start[i] + end[i]) / 2.0
                        for i in range(3))
                    offsets.append((tuple(
                        middle[i] - arm_dir[i]
                        * _dot(middle, arm_dir)
                        for i in range(3)), length))
                if len(offsets) < 3:
                    lines = None
                    break
                # Length-weighted median offset: a long
                # straight arm outweighs the short
                # segments of an end hook running the
                # same way.
                def _weighted_median(index):
                    ordered = sorted(
                        offsets,
                        key=lambda entry: entry[0][index])
                    total = sum(entry[1]
                                for entry in ordered)
                    travelled = 0.0
                    for offset, length in ordered:
                        travelled += length
                        if travelled >= total / 2.0:
                            return offset[index]
                    return ordered[-1][0][index]
                origin = tuple(
                    _weighted_median(i) for i in range(3))
                lines.append((origin, arm_dir))
            if lines is not None:
                (c0, d0), (c1, d1) = lines
                w0 = tuple(c0[i] - c1[i] for i in range(3))
                b = _dot(d0, d1)
                denom = 1.0 - b * b
                if abs(denom) > EPS:
                    t0 = (b * _dot(d1, w0)
                          - _dot(d0, w0)) / denom
                    t1 = (_dot(d1, w0)
                          - b * _dot(d0, w0)) / denom
                    corner = tuple(
                        (c0[i] + d0[i] * t0
                         + c1[i] + d1[i] * t1) / 2.0
                        for i in range(3))
                    # The traced line must actually
                    # follow the two arm lines, not
                    # merely share their directions.
                    distances = []
                    for point in cleaned:
                        best = None
                        for origin, arm_dir in lines:
                            delta = tuple(
                                point[i] - origin[i]
                                for i in range(3))
                            along = _dot(delta, arm_dir)
                            distance = sum(
                                (delta[i]
                                 - arm_dir[i] * along)
                                ** 2
                                for i in range(3)) ** 0.5
                            if best is None \
                                    or distance < best:
                                best = distance
                        distances.append(best)
                    if _median(distances) \
                            <= 0.12 * spike_width:
                        ends = []
                        for origin, arm_dir, original in (
                                (c0, d0, cleaned[0]),
                                (c1, d1, cleaned[-1])):
                            sign = 1.0 if _dot(
                                tuple(original[i]
                                      - corner[i]
                                      for i in range(3)),
                                arm_dir) >= 0 else -1.0
                            # The end on this arm is the
                            # traced end nearer its line.
                            other = cleaned[-1] \
                                if original is cleaned[0] \
                                else cleaned[0]
                            def _line_distance(point):
                                delta = tuple(
                                    point[i] - origin[i]
                                    for i in range(3))
                                along = _dot(delta,
                                             arm_dir)
                                return sum(
                                    (delta[i]
                                     - arm_dir[i] * along)
                                    ** 2
                                    for i in range(3)) ** 0.5
                            if _line_distance(other) \
                                    < _line_distance(original):
                                original = other
                                sign = 1.0 if _dot(
                                    tuple(original[i]
                                          - corner[i]
                                          for i in range(3)),
                                    arm_dir) >= 0 else -1.0
                            reach = 0.0
                            for point in unique:
                                delta = tuple(
                                    point[i] - corner[i]
                                    for i in range(3))
                                along = sign * _dot(
                                    delta, arm_dir)
                                across = sum(
                                    (delta[i]
                                     - arm_dir[i]
                                     * _dot(delta,
                                            arm_dir))
                                    ** 2
                                    for i in range(3)) ** 0.5
                                if across \
                                        <= 0.75 * spike_width:
                                    reach = max(reach,
                                                along)
                            ends.append(tuple(
                                corner[i]
                                + sign * arm_dir[i]
                                * (reach + extension)
                                for i in range(3)))
                        cleaned = [ends[0], corner,
                                   ends[1]]
                        cleaned_widths = [spike_width] * 3
    # Guards against a corrupted axis. The line must
    # run mainly along its own axis: a traced midline
    # whose extent across the bend exceeds its extent
    # along the axis is running across itself, as the
    # transverse line of a D-shaped slab did when the
    # round end was read as a bend. And the line must
    # actually bend by an amount comparable to the
    # residual that triggered detection: a nearly
    # straight line offset to one side of the centre
    # is a straight run seated on one part of the
    # form, not the equidistant centreline of the
    # whole form, so the straight axis through the
    # centre is drawn instead.
    def _extent(direction):
        values = [_dot(point, direction)
                  for point in cleaned]
        return max(values) - min(values)
    extent_along = _extent(direction)
    extent_bend = _extent(directions[bend_axis])
    if extent_along < 0.8 * extent_bend:
        return None
    # A traced line that is straight within a small
    # share of the form's width is a straight axis
    # with tracing noise on it, not a curve: the
    # straight line through the centre is drawn
    # instead, exactly, rather than the noise.
    chord = tuple(cleaned[-1][i] - cleaned[0][i]
                  for i in range(3))
    chord_length = _dot(chord, chord) ** 0.5
    if chord_length > EPS:
        chord_dir = tuple(component / chord_length
                          for component in chord)
        deviation = 0.0
        for point in cleaned:
            delta = tuple(point[i] - cleaned[0][i]
                          for i in range(3))
            along = _dot(delta, chord_dir)
            deviation = max(deviation, sum(
                (delta[i] - chord_dir[i] * along) ** 2
                for i in range(3)) ** 0.5)
        width_typical = _median(cleaned_widths) \
            if cleaned_widths else 0.0
        if deviation <= max(0.04 * span,
                            0.06 * width_typical):
            return None
    if extent_bend < 0.5 * max(residuals):
        return None
    return cleaned, cleaned_widths, bend_axis


def _curved_midline(unique, centroid, directions, spans,
                    axis, extension, primitives=None):
    data = _curved_axis_data(
        unique, centroid, directions, spans, axis,
        extension, primitives)
    return data[0] if data is not None else None

def _station_at(points, widths, fraction):
    """Point, tangent and width at an arc-length fraction."""
    lengths = []
    total = 0.0
    for start, end in zip(points, points[1:]):
        length = sum((end[i] - start[i]) ** 2
                     for i in range(3)) ** 0.5
        lengths.append(length)
        total += length
    if total <= EPS:
        return points[0], (1.0, 0.0, 0.0), widths[0]
    target = fraction * total
    travelled = 0.0
    for index, length in enumerate(lengths):
        if travelled + length >= target or index == len(lengths) - 1:
            ratio = 0.0 if length <= EPS else max(
                0.0, min(1.0, (target - travelled) / length))
            start, end = points[index], points[index + 1]
            point = tuple(start[i] + (end[i] - start[i]) * ratio
                          for i in range(3))
            tangent = _unit(tuple(end[i] - start[i]
                                  for i in range(3))) \
                or (1.0, 0.0, 0.0)
            width = widths[index] + (
                widths[index + 1] - widths[index]) * ratio
            return point, tangent, width
        travelled += length
    return points[-1], (1.0, 0.0, 0.0), widths[-1]


def _local_extent(unique, station, tangent, direction,
                  window, radial=None, radial_limit=None):
    """Extremes of the form along a direction at a station.

    Only points near the station along the tangent, and
    across the width when a radial direction is given,
    so another part of a bent form does not widen the
    station. Returns (low, high) relative to the
    station, or None when too few points are near.
    """
    values = []
    for point in unique:
        delta = tuple(point[i] - station[i] for i in range(3))
        if abs(_dot(delta, tangent)) > window:
            continue
        if radial is not None and radial_limit is not None \
                and abs(_dot(delta, radial)) > radial_limit:
            continue
        values.append(_dot(delta, direction))
    if len(values) < 2:
        return None
    return min(values), max(values)


def axis_polylines(points, axes, extension,
                   primitives=None):
    """Axis lines for one set of points, as polylines.

    ``axes`` is a sequence of axis indexes (0, 1, 2
    for Longitudinal, Transverse, Sagittal). There is
    one line per ticked axis type and no quantity to
    set: the form itself is interpreted, segment by
    segment. Each line runs through the centroid
    along the object's own axis, overshooting the
    object by the Extension on both sides, the way a
    centreline overshoots the outline it refers to.
    Where a curve is detected in the longitudinal
    plane that line is a combination axis: the
    equidistant offset average of the form, a curved
    axis segment concatenated with a straight axis
    segment where the form itself goes from curve to
    straight, the straight segment seated on the
    offset midline of the straight sides and meeting
    the curved segment at their miter intersection,
    counted as the single longitudinal axis it is.
    On such a form the transverse line
    is the single straight radial segment across the
    width at its station on the midline, with
    equidistant ends, never a curved loop, and the
    sagittal line is the single straight segment
    through the thickness at its station. A flat
    object still gets its sagittal line: the span
    along a zero-thickness axis is the extension on
    each side of the centroid.
    """
    if not points:
        return []
    extension = max(0.0, float(extension))
    unique = _unique(points)
    # The form is read from points sampled along its
    # edges, so a straight run known only by its
    # corners weighs as much as a faceted curve. The
    # principal frame itself is read the same way,
    # not from the bare vertices: on a short D-shaped
    # face - one flat face, no thickness, a rectangle
    # barely longer than the semicircular end is wide
    # - the arc contributes a vertex per facet while
    # each parallel side contributes two, so the
    # vertex covariance points diagonally across the
    # form and every axis built on that frame is
    # corrupted, however the later guards judge the
    # traced line. Sampled along their length, the
    # parallel sides outweigh the arc facets, the
    # longitudinal direction is the direction of the
    # sides, and the centre is the centre of the
    # form as read along its edges. Spans are taken
    # from the vertices themselves, so every line
    # still overshoots the outline by the Extension
    # on both sides.
    reading = _densified_points(unique, primitives)
    centroid, directions, _reading_spans = \
        principal_frame(reading)
    directions = _snap_frame(directions, primitives)
    spans = []
    for direction in directions:
        projections = [
            _dot(tuple(point[i] - centroid[i]
                       for i in range(3)), direction)
            for point in unique]
        spans.append((min(projections),
                      max(projections)))
    # The centre the straight axes cross is the centre
    # of the form's bounds in its own frame, not the
    # mean of sampled points: sampling density - arc
    # facets against two corner vertices, a triangulated
    # face against a plain one - drags a mean off the
    # middle, and an axis through it is off centre even
    # when its direction is right. Bounds are read from
    # the vertices, so the middle is the middle.
    centroid = tuple(
        centroid[i] + sum(
            directions[axis][i]
            * (spans[axis][0] + spans[axis][1]) / 2.0
            for axis in range(3))
        for i in range(3))
    spans = [(-(high - low) / 2.0, (high - low) / 2.0)
             for low, high in spans]
    # The longitudinal midline, curved or not, is the
    # reference the transverse and sagittal stations
    # are placed from, so it is read whenever any
    # axis is drawn.
    longitudinal = _curved_axis_data(
        reading, centroid, directions, spans, 0,
        extension, primitives)
    polylines = []
    for axis in axes:
        if axis == 0:
            if longitudinal is not None:
                # One combination axis: curved segment
                # concatenated with straight segment,
                # a single polyline.
                polylines.append(list(longitudinal[0]))
            else:
                low, high = spans[0]
                start = tuple(
                    centroid[i]
                    + directions[0][i] * (low - extension)
                    for i in range(3))
                end = tuple(
                    centroid[i]
                    + directions[0][i] * (high + extension)
                    for i in range(3))
                if sum((end[i] - start[i]) ** 2
                       for i in range(3)) > EPS:
                    polylines.append([start, end])
            continue
        # Transverse and sagittal lines, one each.
        if longitudinal is not None:
            midline, widths, bend_axis = longitudinal
            # The single station sits where the midline
            # passes nearest the centre of the form,
            # measured to the segments themselves. The
            # nearest vertex is not that place: on a
            # line of two points both vertices are ends,
            # and the station landed on an end cap.
            lengths = [sum((end[i] - start[i]) ** 2
                           for i in range(3)) ** 0.5
                       for start, end in zip(
                           midline, midline[1:])]
            total = sum(lengths)
            fraction = 0.5
            if total > EPS:
                best = None
                travelled = 0.0
                for index, (start, end) in enumerate(
                        zip(midline, midline[1:])):
                    step = tuple(end[i] - start[i]
                                 for i in range(3))
                    denom = _dot(step, step)
                    ratio = 0.0 if denom <= EPS else max(
                        0.0, min(1.0, _dot(
                            tuple(centroid[i] - start[i]
                                  for i in range(3)),
                            step) / denom))
                    near = tuple(
                        start[i] + step[i] * ratio
                        for i in range(3))
                    distance = sum(
                        (centroid[i] - near[i]) ** 2
                        for i in range(3))
                    if best is None or distance < best[0]:
                        best = (distance, travelled
                                + lengths[index] * ratio)
                    travelled += lengths[index]
                fraction = best[1] / total
            station, tangent, width = _station_at(
                midline, widths, fraction)
            radial = _unit(tuple(
                directions[bend_axis][i]
                - _dot(directions[bend_axis], tangent)
                * tangent[i] for i in range(3)))
            if axis == bend_axis:
                direction = radial or directions[axis]
                half = width / 2.0 + extension
                centre = station
            else:
                direction = _unit(tuple(
                    directions[axis][i]
                    - _dot(directions[axis], tangent)
                    * tangent[i] for i in range(3))) \
                    or directions[axis]
                extent = _local_extent(
                    unique, station, tangent, direction,
                    max(width, spans[0][1] - spans[0][0])
                    / 4.0,
                    radial=radial,
                    radial_limit=0.85 * width
                    if width > EPS else None)
                if extent is None:
                    low, high = spans[axis]
                    half = (high - low) / 2.0 + extension
                    centre = station
                else:
                    half = (extent[1] - extent[0]) / 2.0 \
                        + extension
                    middle = (extent[0] + extent[1]) / 2.0
                    centre = tuple(
                        station[i] + direction[i] * middle
                        for i in range(3))
            polylines.append([
                tuple(centre[i] - direction[i] * half
                      for i in range(3)),
                tuple(centre[i] + direction[i] * half
                      for i in range(3))])
            continue
        # Longitudinal straight, but the form may
        # bend across this axis itself; then this
        # axis is likewise one combination axis.
        curved = _curved_axis_data(
            reading, centroid, directions, spans, axis,
            extension, primitives)
        if curved is not None:
            polylines.append(curved[0])
            continue
        direction = directions[axis]
        low, high = spans[axis]
        start = tuple(centroid[i]
                      + direction[i] * (low - extension)
                      for i in range(3))
        end = tuple(centroid[i]
                    + direction[i] * (high + extension)
                    for i in range(3))
        if sum((end[i] - start[i]) ** 2
               for i in range(3)) > EPS:
            polylines.append([start, end])
    return polylines


def axis_segments(points, axes, extension,
                  primitives=None):
    """Axis lines as straight segments between points.

    A curved axis contributes one segment per step of
    its polyline, so the drawn line follows the bend.
    """
    segments = []
    for polyline in axis_polylines(
            points, axes, extension, primitives):
        for start, end in zip(polyline, polyline[1:]):
            segments.append((start, end))
    return segments


# ---------------------------------------------------------------- scene io

def _point(value):
    """Any IngeTrazo point-like value as an (x, y, z) tuple."""
    pos = getattr(value, "pos", None)
    if pos is None:
        pos = getattr(value, "position", None)
    if pos is not None:
        value = pos
    coords = []
    for name in ("x", "y", "z"):
        coord = getattr(value, name, None)
        if coord is None:
            return None
        coords.append(float(coord() if callable(coord)
                            else coord))
    return tuple(coords)


def _mapped(point, matrix):
    if matrix is None:
        return point
    try:
        return _point(matrix.map(QVector3D(*point)))
    except Exception:
        return point


def _edge_points(edge):
    """Points of one edge, following its curve if any."""
    curve = getattr(edge, "curve", None)
    if curve is not None:
        for name in ("points", "polyline", "vertices"):
            raw = getattr(curve, name, None)
            if raw:
                points = [_point(item) for item in list(raw)]
                points = [point for point in points
                          if point is not None]
                if len(points) >= 2:
                    return points
    points = []
    for name in ("v0", "v1", "a", "b"):
        vertex = getattr(edge, name, None)
        if vertex is not None:
            point = _point(vertex)
            if point is not None:
                points.append(point)
        if len(points) == 2:
            break
    return points


def _mesh_primitives(mesh, matrix=None):
    """Faces and edges of a mesh as point lists.

    Each face is one primitive and each edge another,
    in world coordinates. Keeping the primitives apart,
    instead of flattening every vertex into one point
    cloud, is what lets separate objects stored in the
    same group be told apart by connectivity.
    """
    primitives = []
    if mesh is None:
        return primitives
    for face in list(getattr(mesh, "faces", None) or []):
        points = []
        for vertex in list(getattr(face, "vertices", None)
                           or []):
            point = _point(vertex)
            if point is not None:
                points.append(_mapped(point, matrix))
        if points:
            primitives.append(points)
    for edge in list(getattr(mesh, "edges", None) or []):
        points = [_mapped(point, matrix)
                  for point in _edge_points(edge)]
        if points:
            primitives.append(points)
    return primitives


def _mesh_points(mesh, matrix=None):
    """World points of every face and edge vertex in a mesh."""
    return [point
            for primitive in _mesh_primitives(mesh, matrix)
            for point in primitive]


def _image_primitives(images, matrix):
    """One primitive per inserted image, its corners."""
    primitives = []
    for image in list(images or []):
        points = []
        for corner in list(getattr(image, "corners", None)
                           or []):
            point = _point(corner)
            if point is not None:
                points.append(_mapped(point, matrix))
        if points:
            primitives.append(points)
    return primitives


def _group_primitives(group):
    """Primitives of a group, placements applied."""
    placements = None
    if iter_placements is not None:
        try:
            placements = list(iter_placements(group))
        except Exception:
            placements = None
    if placements:
        primitives = []
        for placement, matrix in placements:
            primitives.extend(_mesh_primitives(
                getattr(placement, "mesh", None), matrix))
            primitives.extend(_image_primitives(
                getattr(placement, "images", None), matrix))
        if primitives:
            return primitives
    matrix = getattr(group, "xform", None)
    primitives = _mesh_primitives(
        getattr(group, "mesh", None), matrix)
    primitives.extend(_image_primitives(
        getattr(group, "images", None), matrix))
    return primitives


def _group_points(group):
    """World points of a group, placements applied."""
    return [point for primitive in _group_primitives(group)
            for point in primitive]


def object_primitives(item):
    """Face and edge primitives of one selected item.

    Groups contribute every face and edge with
    placements applied, a face itself, an edge itself
    (following its curve) and a vertex as a lone point.
    """
    if Group is not None and isinstance(item, Group):
        return _group_primitives(item)
    mesh = getattr(item, "mesh", None)
    if mesh is not None:
        return _mesh_primitives(mesh,
                                getattr(item, "xform",
                                        None))
    vertices = getattr(item, "vertices", None)
    if vertices:
        points = [_point(vertex) for vertex in list(vertices)]
        points = [point for point in points
                  if point is not None]
        return [points] if points else []
    if hasattr(item, "v0") or hasattr(item, "curve"):
        points = _edge_points(item)
        return [points] if points else []
    point = _point(item)
    return [[point]] if point is not None else []


def object_points(item):
    """World points of one selected item, or [] if none."""
    return [point
            for primitive in object_primitives(item)
            for point in primitive]


def connected_components(primitives):
    """Point lists of the connected objects in primitives.

    Two primitives belong to the same object when they
    share a vertex, within a tolerance scaled to the
    whole selection, and that joining is transitive
    through faces and edges. This is the separation
    rule: different objects stored in one group - a
    prism beside a curved slab, sharing no vertex -
    come out as different components, each to get its
    own axis lines, while pieces that touch at a
    vertex or join along an edge stay one object.
    Components keep the order their first primitive
    appeared in, so the result is deterministic.
    """
    return [[point for primitive in component
             for point in primitive]
            for component in
            connected_component_primitives(primitives)]


def connected_component_primitives(primitives):
    """Primitive lists of the connected objects.

    The same separation as ``connected_components``,
    keeping each face and edge apart, so the silhouette
    of a composite curved-and-straight form can be read
    from its faces instead of from loose vertices.
    """
    primitives = [list(primitive)
                  for primitive in primitives if primitive]
    if not primitives:
        return []
    points = [point for primitive in primitives
              for point in primitive]
    low, high = bounds_of(points)
    diagonal = sum((high[i] - low[i]) ** 2
                   for i in range(3)) ** 0.5
    tolerance = max(1.0e-7, diagonal * 1.0e-7)
    parent = list(range(len(primitives)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        first, second = find(first), find(second)
        if first != second:
            parent[max(first, second)] = min(first, second)

    grid = {}
    for index, primitive in enumerate(primitives):
        for point in primitive:
            cell = tuple(int(math.floor(point[i]
                                        / tolerance))
                         for i in range(3))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        near = (cell[0] + dx, cell[1] + dy,
                                cell[2] + dz)
                        for other, other_point in grid.get(
                                near, ()):
                            if sum((point[i]
                                    - other_point[i]) ** 2
                                   for i in range(3)) \
                                    <= tolerance ** 2:
                                union(index, other)
            grid.setdefault(cell, []).append((index, point))
    components = {}
    for index, primitive in enumerate(primitives):
        components.setdefault(find(index),
                              []).append(primitive)
    return [components[root] for root in sorted(components)]


def selected_items(scene):
    """Current selection, minus earlier axis line groups.

    Excluding groups named "Axis lines" keeps a redraw
    from measuring its own previous output when that
    group is still selected after drawing.
    """
    selection = getattr(scene, "selection", None)
    items = list(selection or [])
    return [item for item in items
            if getattr(item, "name", None) != GROUP_NAME]


def _add_edge(mesh, start, end):
    """Add one loose edge to a mesh; True when it landed.

    Tries the native line constructors in turn and
    verifies the edge count actually grew, so a method
    that exists but does nothing is not trusted.
    """
    before = len(list(getattr(mesh, "edges", None) or []))
    a = QVector3D(*start)
    b = QVector3D(*end)
    attempts = []
    for name in ("add_edge", "add_line", "add_segment"):
        method = getattr(mesh, name, None)
        if callable(method):
            attempts.append(lambda m=method: m(a, b))
            attempts.append(lambda m=method: m(start, end))
    for attempt in attempts:
        try:
            attempt()
        except Exception:
            continue
        if len(list(getattr(mesh, "edges", None)
                    or [])) > before:
            return True
    try:
        from core.mesh import Edge, Vertex
        edge = Edge(Vertex(a), Vertex(b))
        mesh.edges.append(edge)
    except Exception:
        return False
    return len(list(getattr(mesh, "edges", None)
                    or [])) > before


def draw_axis_lines(scene, axes, extension,
                    per_object=True):
    """Create the "Axis lines" group for the selection.

    ``axes`` is a sequence of axis indexes (0, 1, 2
    for Longitudinal, Transverse, Sagittal). Returns
    (group, line_count, object_count), or (None, 0, 0)
    when nothing usable is selected. With
    ``per_object`` the object count is the number of
    connected components in the selection: different
    objects inside one group are separated and each
    gets its own set, never an axis line spanning
    between them. Without it, one combined set is
    drawn for the whole selection, as asked.
    """
    if not CORE_OK:
        raise RuntimeError(
            "IngeTrazo core is not available: %s"
            % CORE_ERROR)
    primitives = []
    for item in selected_items(scene):
        primitives.extend(object_primitives(item))
    if not primitives:
        return None, 0, 0
    if per_object:
        primitive_sets = connected_component_primitives(
            primitives)
    else:
        primitive_sets = [primitives]
    sets = [[point for primitive in primitive_set
             for point in primitive]
            for primitive_set in primitive_sets]
    polylines = []
    for points, primitive_set in zip(sets, primitive_sets):
        polylines.extend(axis_polylines(
            points, axes, extension, primitive_set))
    if not polylines:
        return None, 0, len(sets)
    output = Mesh()
    created = 0
    for polyline in polylines:
        steps = [(_add_edge(output, start, end))
                 for start, end in zip(polyline,
                                       polyline[1:])]
        if steps and all(steps):
            created += 1
    if not created:
        raise RuntimeError(
            "Could not create loose lines in a group mesh.")
    result = Group(output, name=GROUP_NAME)
    scene.groups.append(result)
    try:
        scene.selection.clear()
        scene.selection.add(result)
    except Exception:
        pass
    return result, created, len(sets)


# ---------------------------------------------------------------- panel

class AxisLinesPanel(QWidget):
    """Pinned panel: axes, extension, scope, draw."""

    def __init__(self, app=None, parent=None):
        super().__init__(parent)
        self._app = app
        layout = QVBoxLayout(self)

        self.axis_checks = []
        for index, name in enumerate(AXES):
            check = QCheckBox("%s axis" % name)
            check.setChecked(index < 2)
            check.setToolTip(
                "Draw the %s centreline through the "
                "centroid, along the object's own "
                "orientation, overshooting its bounds "
                "by the Extension on both sides. If a "
                "curve is detected in its plane, the "
                "line is curved, following the "
                "equidistant offset average of the "
                "form, at the same distance from both "
                "sides along its whole length."
                % name.lower())
            self.axis_checks.append(check)
            layout.addWidget(check)

        form = QFormLayout()
        self.extension = QDoubleSpinBox()
        self.extension.setRange(0.0, 10000.0)
        self.extension.setDecimals(2)
        self.extension.setSingleStep(0.05)
        self.extension.setValue(0.5)
        self.extension.setToolTip(
            "How far each axis line extends beyond the "
            "object bounds on each side.")
        form.addRow("Extension", self.extension)
        layout.addLayout(form)

        self.per_object = QCheckBox("One set per object")
        self.per_object.setChecked(True)
        self.per_object.setToolTip(
            "Ticked, every separate object gets axis "
            "lines in its own orientation: different "
            "objects inside one group are separated by "
            "connectivity, so each gets its own set, "
            "while pieces that touch stay one object. "
            "Unticked, one set is drawn for the combined "
            "points of the whole selection.")
        layout.addWidget(self.per_object)

        self.draw_button = QPushButton("Draw axis lines")
        self.draw_button.clicked.connect(self._draw)
        layout.addWidget(self.draw_button)

        self.status = QLabel(
            "Select objects, then draw their axis lines.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)

    def _scene(self):
        app = self._app
        for attr in ("scene", "model"):
            scene = getattr(app, attr, None)
            if scene is not None:
                return scene() if callable(scene) else scene
        window = getattr(app, "window", None)
        if callable(window):
            window = window()
        for attr in ("scene", "model"):
            scene = getattr(window, attr, None)
            if scene is not None:
                return scene() if callable(scene) else scene
        return None

    def _draw(self):
        try:
            scene = self._scene()
            if scene is None:
                self.status.setText("No scene available.")
                return
            axes = [index for index, check
                    in enumerate(self.axis_checks)
                    if check.isChecked()]
            if not axes:
                self.status.setText(
                    "Tick at least one axis.")
                return
            started = time.time()
            _group, count, objects = draw_axis_lines(
                scene, axes, self.extension.value(),
                per_object=self.per_object.isChecked())
            elapsed = time.time() - started
            if not count:
                self.status.setText(
                    "Nothing selected: select objects "
                    "first, then draw.")
                return
            self.status.setText(
                "Drew %d axis lines for %d separate "
                "object(s) in %.2f s."
                % (count, objects, elapsed))
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))


_APP = None
_PANEL = None


def setup(app):
    """Pin the panel in the plugins window from the start."""
    global _APP, _PANEL
    _APP = app
    if not CORE_OK:
        return None
    try:
        panel = AxisLinesPanel(app)
        _PANEL = panel
        try:
            dock = app.add_panel(PLUGIN_NAME, panel,
                                 name="axis_lines")
            panel._dock = dock
        except Exception:
            panel._dock = None
        return panel
    except Exception:
        traceback.print_exc()
        _PANEL = None
        return None


class AxisLinesTool(Tool):
    """Extensions menu entry: bring the pinned panel forward."""

    name = PLUGIN_NAME
    description = ("Draw longitudinal, transverse and "
                   "sagittal axis lines of the selected "
                   "objects, in their own orientation.")
    uses_snap = False
    allow_inferences = False

    def on_activate(self, viewport):
        global _APP, _PANEL
        if _PANEL is None and ExtensionApp is not None:
            try:
                window = viewport.window()
                app = ExtensionApp(window, "axis_lines")
                _APP = app
                setup(app)
            except Exception:
                traceback.print_exc()
        if _PANEL is not None:
            try:
                if _APP is not None and getattr(
                        _PANEL, "_dock", None) is not None:
                    _APP.show_panel(_PANEL._dock)
                _PANEL.show()
                _PANEL.raise_()
            except Exception:
                pass
