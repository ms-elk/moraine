# Built-in checks

## checks (built-in validate checks)

The contract of every check `validate` runs with no entry in the
file. Per check: criterion, waivability, how an instanced output is
quantified, and whether the entry appears when green. Asserts
(`mo.assert_<kind>`, gating the same way) and budgets have their own
sections. An output parents hold (see *parents*) is checked for its
shape once, unplaced, and for where it is in every placement; it
keeps one entry and one waiver. Per output, an entry each under
`--full`, green or red:

- `finite`: no NaN/inf anywhere in the value: vertices, normals, UVs,
  extra attribute slots, instance transforms, material factors and
  texture pixels (an image output: its pixels). A placement whose
  vertices or copies land beyond what a float32 holds fails it too,
  named under `detail.placements`. Not waivable. Every
  other check on a non-finite output is skipped.
- `no_degenerate_tris`: no triangle whose height over its longest
  edge is 1e-9 m or less; usually exactly-coplanar boolean operands,
  duplicate points, or a collapsed scale. Vertices are stored
  float32, so a placement can fail a triangle the part's own asset
  passed: scaled down, or moved where one float32 step reaches its
  thickness (a 0.01 mm feature at 250 m). Not waivable. Prototype only
  (copies do not change shape).
- `watertight`: the surface is closed after welding coincident
  vertices. Not waivable. Prototype only.
- `scale_sane`: the largest dimension lies in [0.001, 1000] m (an
  instanced output: over all copies; an output parents hold: over
  all its placements). Not waivable.
- `instancing_intact`: instanced outputs only, always green with the
  copy count: instancing reached the output unmerged.
- `not_sunk`: the true minimum y over every copy's actual vertices is
  no lower than 1e-3 m below the ground plane, in every placement (a
  failing entry names the lowest under `detail.placement`), so a
  part built around the origin and lifted by its parent passes.
  Waivable per output
  (`mo.waive("<output>", "not_sunk")`) for deliberate
  below-ground geometry only.

Asset-level (`asset_checks` in the report; under `--full` one entry,
green or red, when at least one geometry output passes `finite`):

- `grounded`: the asset's lowest point, each output where its
  parents place it, is no more than 1e-3 m above
  the ground plane. How far it reaches below is `not_sunk`'s to
  judge. Waivable at the asset level (`mo.waive_asset("grounded")`)
  for support outside the asset.

Under `--full`, listed only on failure, waiver, or an unquantified
copy or placement:

- `not_enclosed`: the output does not lie entirely inside another
  single-mesh output's solid that is finite, watertight, and opaque
  (base-color alpha exactly 1.0; textures carry no alpha). Containment
  is solid, never a bounds test alone: the inner's bounds lie within
  the container's, and by kernel volume the part of the inner that
  lies in the container is the inner's whole volume to within 1e-4
  of it, and the container is larger than the inner by more than
  that. So a part that sits in a hollow passes here
  (interpenetration is the overlap guard's).
  An open inner surface cannot be built as a solid and is skipped.
  That is under-reporting, never a false fail. An instanced output is
  an inner candidate only, judged over all its copies together: it
  fails when every copy is enclosed; when some copy's box lies inside
  a container's box without a failure, the green entry names the
  output under `unchecked.instanced_copies`. Per-copy enclosure is not
  tested. Placements count as copies do, each placement of a
  container being a container: the output fails when every placement
  is enclosed, and when some are, the green entry names them under
  `unchecked.placements`. Waivable per output (`mo.waive("<output>", "not_enclosed")`) for an
  intentional interior part.
- `material_name_unique`: one material name bound to one content
  (name + factors + textures) across the asset's outputs; listed on
  every colliding output, the sides named with their route (authored
  here, or via which `asset_ref` node) and either fix offered. Not
  waivable: the GLB writer's hard error, mirrored.

Advisory `warnings` (never gating; root-asset nodes only. A node
inside a referenced asset is the producer's edit site and its own
validate's finding, never re-raised in a consumer):

- `attributes_dropped` / `groups_dropped` / `material_dropped`: a
  topology-rebuilding op dropped slots, face groups, or a material an
  input carried **and the loss reaches an output** (still absent at
  the outputs named); a loss re-authored downstream, a value that
  only anchors, and the slots and face groups of one that only cuts
  are not reported.
- `flat_shading`: a boolean output with curved surface (an edge
  where `smooth_normals` at its default 30 deg would change a normal)
  reaches this material with no shading-replacing op in between; an
  all-planar boolean output shades identically either way and is not
  reported.

Beyond the per-output entries the report carries: `moraine_version`,
the tool that produced the report (leading the object; the export
manifest and the `screenshot` report carry the same key, so two
installs can never be confused through their answers); `mates`, one row
per root `mate` node with the origin provenance per role (see *mate*);
`ref_assets`, one row per referenced (asset, override identity) with
`asserts_total` / `asserts_ok`, the fold of that bundle's green assert
entries (see *Asset assertions*), and `params_total` / `params_ok`
when the referenced asset declares ranged knobs; `params`, one
gating entry per declared knob that carries a range, or an accepted
value (`param`, `ok`,
`value`, `min`, `max`, `from` for a value accepted in the viewer or
set by a consumer, and `fix` on failure: a value outside the range,
or a value in `params.json` of another kind than the knob's, shown
as `mismatch`), a referenced asset's failing knobs included with
their `asset`; `by_site`, the failing entries counted by the line
they share, and by `via` where they came through more than one call, so
one wrong expression in a loop reads as one row; `absent`, the
outputs the asset does not have, a name a requirement takes that
nothing declares or an output without copies (see *Asset
assertions*); `consumers`, the
projects that reference this one (see *build*); `serve`, the running
server's file-watch liveness (`watch: "alive" | "dead"`, with its
`port` and `project`) when a `moraine serve` on `--port` serves this
root.
By default the report states each gating list as counts
(`outputs_total` / `outputs_ok`, `asserts_total` / `asserts_ok`, and
so on) with its failing entries, keeps `warnings`, `mates`,
`ref_assets`, `by_site`, `absent`, `consumers`, and `serve`, and counts every
green entry's honesty key (`unchecked`, `ceded`, `stronger`) at the
top level under that key: `entries`, and by name what they hold, as
in `"ceded": {"entries": 1, "pairs": 312}`. Waived checks are
counted by check under `waived`, as in `{"not_sunk": 2}`. `--full`
lists the asset's green entries too, and of a referenced asset's
those that carry one of the three keys; its others stay counted in
its `ref_assets` row. The counts and rollups are in both forms under
the same keys. A
workspace sweep nests each project's report, without `consumers`
since it checks them itself, and adds `not_swept`: the asset files
below the project level the sweep did not reach.
Every entry that names an output, an assert, or a knob carries its
`site`, the recipe file and line to edit, with `via` where it was
made inside a function (see *ids*). The built-in overlap guard's
entry (`no_overlap`) was written on no line and carries none.
`--param ID=VALUE`, repeatable, judges one project under the values
given for its declared knobs, over an accepted value, and writes no
file: neither `params.json` nor the IR, and the viewer does not move.
The report names them under `params_given`. A value outside the
declared range is judged too: its `params` entry fails (the report is
red), and the other entries say what the shape does there, which is
how to find where a range should end without editing it. VALUE is JSON
(`2.4`, `true`, `[1,2,3]`), and for a string knob the text itself.
An id given twice is refused.
`--profile <name>` appends the export profile's own checks and the
report names it under `profile`. A `level: "warn"` check is advisory
and is one `warnings` row per check and `fix`: the check's name under
`warning`, as on every row of the list, and the `outputs` it failed
on. `gltf` adds one row of its own, `root_parent_placed` (see
*parents*).
