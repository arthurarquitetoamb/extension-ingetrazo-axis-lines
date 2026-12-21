# Axis Lines

An IngeTrazo plugin that draws axis lines (centerlines) for the
selected objects, along each object's own orientation. The axes are
named for the form, not for the world: the **Longitudinal** axis runs
along the main length, the **Transverse** axis across the width and
the **Sagittal** axis through the thickness or height. They are
mutually perpendicular, pass through the centre of the form and
overshoot its bounds on both sides, the way a centreline overshoots
the outline it refers to in a technical drawing.

Tested in IngeTrazo 0.6.6.

<img width="3840" height="2716" alt="axis" src="https://github.com/user-attachments/assets/94fc4427-b044-435a-ac30-b69006618047" />

## How the axes are read from the form

There are no world X, Y or Z options, and no quantity to set per
axis type. The orientation is read from the geometry itself,
sampled along its edges, and snapped to the orthogonal triad of
side directions the form itself repeats - long parallel edges and
large flat faces. A rotated box therefore gets axes along its own
sides, a cone or a pyramid gets its symmetry frame, and a wedge
gets length, width and height rather than its slope. Triangulation
diagonals shared by coplanar faces are not sides and are never read
as such. Where the geometry itself leaves a direction undefined,
such as the cross axes of a round cylinder, a fixed convention
picks it, so the same object always gets the same axes, never a
random direction.

The reading is parsimonious: a straight axis is preferred, and a
curved one must earn its place.

- **Straight forms keep straight axes.** A tapered form - cone,
  pyramid, wedge, triangular prism - whose cross-section shrinks
  along the axis is not bent, however its slice centroids wander:
  it gets a straight symmetry axis. A round end is not a bend
  either: on a D-shaped slab the longitudinal line is the straight
  equidistant centreline between the parallel sides, and the
  transverse line is straight across the width through the centre.
- **Curved forms get a curved axis.** If a curve is detected in
  the plane of an axis - a bent tube, a curved wall or slab - that
  axis line is itself curved, calculated as the equidistant offset
  average of the form, like a concentric inset: in each slice
  across the bend the axis point is the mean of the inner and
  outer sides, at the same distance from both along the whole
  length, ends included, the way the meeting line of two offsets
  respects equidistance. It is sampled in small, near-equal
  tangent steps, so it reads as a continuous curved inset, never
  as broken straight pieces and never as a smoothed line flattened
  toward its chord. A bent form is recognised by keeping its
  thickness across the bend from end to end.
- **Combination axes.** A form combining a curve with a straight
  run keeps one longitudinal line through both. A curved slab in
  plan with a straight extension, for example, gets one
  combination axis: a curved axis segment concatenated with a
  straight axis segment, drawn and counted as the single
  longitudinal axis it is. The straight segment is seated exactly
  on the offset midline of the straight sides, equidistant from
  both and overshooting the end cap, and it meets the curved
  segment at their intersection, the miter point of the two offset
  lines, even where the straight run joins the curve at a kink
  instead of tangentially. It never deviates toward one side in
  the straight run and never stops at the curve. Two straight
  arms, as in an L-shaped slab, are likewise read as two straight
  segments meeting at their intersection, with a sharp corner.
- **Transverse on a curve is radial.** On a curved form the
  transverse line is not curved: it is the straight radial segment
  across the width at its station on the midline, with equidistant
  ends, the way a station line crosses a curved wall. The sagittal
  line is likewise a straight segment through the thickness at its
  station.

## Separate objects in the same group

With **One set per object** ticked (the default), every separate
object gets its own set of axis lines in its own orientation.
Separate means connected: geometry inside one group is split into
connected components - faces and edges joined through shared
vertices - so a hexagonal prism and a curved slab stored in the
same group are two objects and never share an axis line, while
pieces that touch or join stay one object. Unticked, a single set
is drawn for the combined points of the whole selection instead.

Points are read in world coordinates, applying group placements,
so a moved or instanced object gets its axis lines where it
actually stands. The lines are created as loose edges, with no
faces, in a new group named "Axis lines". The selected objects are
kept untouched, and drawing again adds another group, so earlier
axis lines can be deleted as one group. An "Axis lines" group left
selected is ignored on a redraw, so the plugin never measures its
own output.

## Controls

- **Longitudinal axis**, **Transverse axis**, **Sagittal axis** -
  which centrelines to draw. Longitudinal and Transverse are
  ticked by default.
- **Extension** - how far each axis line extends beyond the object
  bounds on each side, in model units. Starts at 0.5. On a curved
  axis the overshoot follows the curve at both ends.
- **One set per object** - separate connected objects, including
  different objects inside one group, each with its own set, or
  one combined set for the whole selection.
- **Draw axis lines** - reads the current selection (groups, faces
  or loose edges) and draws. There is nothing to capture first;
  the selection is read when the button is clicked. The status
  line reports how many axis lines were drawn, for how many
  separate objects, and how long it took.

## Usage

1. Select one or more objects.
2. Tick the axes wanted and set the Extension.
3. Click **Draw axis lines**. The lines appear in a new "Axis
   lines" group, ready to be used as references for alignment,
   sectioning, symmetry checks or further modelling, or to be
   deleted as one group when no longer needed.

## Installation

Copy `axis_lines.py` into the IngeTrazo plugins folder and restart
IngeTrazo. The panel appears in the plugins window.

## License

GPL-3.0-or-later. This program is free software: you can
redistribute it and/or modify it under the terms of the GNU General
Public License as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later version.
