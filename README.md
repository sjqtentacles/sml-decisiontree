# sml-decisiontree

[![CI](https://github.com/sjqtentacles/sml-decisiontree/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-decisiontree/actions/workflows/ci.yml)

CART decision trees — classification and regression — in pure Standard ML.
Samples are numeric feature vectors (`real list`); classification labels are
`int`, regression targets are `real`. Trees are grown greedily, choosing at
each node the `(feature, threshold)` split that minimises weighted child
impurity (Gini or entropy for classification, variance for regression). No
FFI, no external dependencies, and **deterministic**, byte-identically under
both [MLton](http://mlton.org/) and [Poly/ML](https://www.polyml.org/).

## Status

- 80 assertions, green on MLton and Poly/ML.
- Basis library only; no vendored dependencies, builds standalone.
- Pure and deterministic across compilers: no FFI, no wall-clock, no ambient
  randomness, no threads. Fitting the same dataset with the same
  hyper-parameters always yields the same tree, and every prediction is
  byte-identical across runs and compilers.

## Determinism

The split search is fully deterministic, so trees never depend on input
ordering beyond what the data implies:

- Candidate thresholds for a feature are the **midpoints of its sorted unique
  values** among a node's samples. A sample goes left iff `value <= threshold`.
- The chosen split **minimises weighted child impurity**. Ties in the score
  are broken by **lowest feature index, then lowest threshold**. Gini scores
  are compared exactly; entropy and variance scores closer than 1e-12 of the
  node's own impurity count as tied, so rounding does not decide.
- A node becomes a leaf at `maxDepth`, when it holds fewer than `minSplit`
  samples, when it is pure, or when no split separates its samples.
- A classification leaf predicts the **plurality** class (ties to the lowest
  label); a regression leaf predicts the **mean** of its targets.

Sorting uses a Basis-only stable merge sort (not `ListMergeSort`, which is
non-portable). All comparisons on predictions should use a tolerance, never
`Real.toString`, which differs across compilers.

## Install

With [`smlpkg`](https://github.com/diku-dk/smlpkg):

```
smlpkg add github.com/sjqtentacles/sml-decisiontree
smlpkg sync
```

Include the MLB from your own:

```
local
  $(SML_LIB)/basis/basis.mlb
  lib/github.com/sjqtentacles/sml-decisiontree/... (via smlpkg)
in
  ...
end
```

This brings `structure DecisionTree` into scope.

## Quick start

```sml
structure T = DecisionTree

(* classification: x <= 2 -> 0, x >= 3 -> 1 *)
val clf =
  T.fitClassifier { maxDepth = 4, minSplit = 2 }
    { features = [[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]]
    , labels   = [  0,     0,     0,     1,     1,     1  ] }

val c0 = T.predictClass clf [2.0]   (* 0 *)
val c1 = T.predictClass clf [3.0]   (* 1 *)

(* regression: a step function, recovered exactly *)
val reg =
  T.fitRegressor { maxDepth = 4, minSplit = 2 }
    { features = [[1.0], [2.0], [4.0], [6.0], [8.0], [9.0]]
    , targets  = [10.0,  10.0,  10.0,  20.0,  20.0,  20.0 ] }

val y0 = T.predict reg [3.0]    (* 10.0 *)
val y1 = T.predict reg [7.0]    (* 20.0 *)

(* impurity helpers are exposed *)
val g = T.gini [4, 4]                       (* 0.5            *)
val h = T.entropy [1, 1, 1, 1]              (* ln 4 (nats)    *)
val v = T.variance [0.0, 2.0, 4.0, 6.0]     (* 5.0            *)
```

## API (`signature DECISION_TREE`)

```sml
type tree                                          (* abstract, fitted tree *)
type params = { maxDepth : int, minSplit : int }

exception InvalidData of string

datatype criterion = Gini | Entropy

(* impurity helpers *)
val gini     : int list -> real     (* Gini index of per-class counts        *)
val entropy  : int list -> real     (* entropy in nats of per-class counts    *)
val variance : real list -> real    (* population variance (regression cost)  *)

(* fitting *)
val fitClassifier     : params -> { features : real list list, labels  : int list }  -> tree
val fitClassifierWith : criterion -> params
                          -> { features : real list list, labels : int list } -> tree
val fitRegressor      : params -> { features : real list list, targets : real list } -> tree

(* prediction *)
val predict      : tree -> real list -> real   (* class as real, or value *)
val predictClass : tree -> real list -> int    (* predict, rounded        *)

(* introspection *)
val depth     : tree -> int    (* deepest leaf; a single-leaf tree is depth 0 *)
val numLeaves : tree -> int    (* number of leaves (>= 1)                     *)
```

### Conventions

- **Features** are one `real list` per sample, all the same length (the
  feature dimension). `fitClassifier`/`fitRegressor` raise `InvalidData` on an
  empty dataset, ragged rows, a feature/label count mismatch, a NaN feature,
  or a NaN or infinite regression target. `predict`/`predictClass` raise it
  when the sample's length differs from the training rows', and
  `gini`/`entropy` raise it on a negative count.
- **Splits** send a sample left iff its feature value is `<= threshold`.
- `fitClassifier` uses **Gini**; `fitClassifierWith Entropy` uses entropy.
  Both produce identical splits on cleanly separable data.
- `predict` returns the class as a `real` for classifiers (use `predictClass`
  for the rounded integer label) and the predicted value for regressors.
- `maxDepth = 0` yields a single leaf (a "stump"): the plurality class or the
  global mean target.

## Build & test

```
make test        # MLton
make test-poly   # Poly/ML
make all-tests   # both
make example     # build + run examples/demo.sml
make clean
```

Both compilers run the same strict-TDD suite (85 assertions): the exposed
impurity helpers (Gini / entropy / variance) against hand-derived closed
forms; a linearly separable and a 2-D quadrant classification problem each
reaching 100% training accuracy; the `maxDepth` and `minSplit` stopping rules;
plurality leaves with majority and tie cases; a constant-target regression
returning that constant; a step function recovered exactly; and determinism
(the same dataset fit twice agrees on every probe, with tie-breaking by lowest
feature index then lowest threshold). All real comparisons go through an
epsilon, never stringified reals.

## Example

`make example` fits a classification tree and a regression tree and prints
their structure and predictions (byte-identical under MLton and Poly/ML):

```
=== sml-decisiontree demo =====================================

Classification tree  (class 1 iff x0 > 5 and x1 > 5)
  fitted depth = 2,  leaves = 3
  predictions:
    [9.0, 9.0] -> class 1
    [1.0, 1.0] -> class 0
    [9.0, 1.0] -> class 0
    [4.0, 9.0] -> class 0
    [6.0, 6.0] -> class 0

Regression tree  (step: x0 < 5 -> 10, x0 >= 5 -> 20)
  fitted depth = 1,  leaves = 2
  predictions:
    [0.0] -> 10.0
    [3.0] -> 10.0
    [4.0] -> 10.0
    [6.0] -> 20.0
    [7.0] -> 20.0
    [100.0] -> 20.0

Impurity helpers
  gini    [4, 4]       = 0.5000
  entropy [1,1,1,1]    = 1.3863  (= ln 4)
  variance [0,2,4,6]   = 5.0000

===============================================================
```

### Poly/ML note

CI builds Poly/ML 5.9.1 from source rather than using the Ubuntu package
(Poly/ML 5.7.1), whose X86 code generator can crash on some inputs. See
`.github/workflows/ci.yml`.

## License

MIT — see [LICENSE](LICENSE).
