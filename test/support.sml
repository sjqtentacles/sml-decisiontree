(* support.sml -- shared helpers for the sml-decisiontree tests.

   Predictions, impurities, and regression outputs are floating point, so
   comparisons go through an explicit epsilon (`approx`) rather than string or
   structural equality: `Real.toString` differs between MLton and Poly/ML, and
   the closed-form expectations only match up to rounding. A loose `eps`
   (1e-9) pins the algebraic identities; a couple of checks use a wider inline
   tolerance.

   The fixtures here are the small hand-derived datasets that several suites
   reuse: a linearly separable / pure-split classification problem, a
   multi-class grid, and a couple of regression targets. Keeping them here
   leaves the per-suite files focused on the assertions. *)

structure Support =
struct
  structure T = DecisionTree

  val eps = 1E~9
  fun approx (a, b) = Real.abs (a - b) <= eps
  fun approxTol tol (a, b) = Real.abs (a - b) <= tol

  fun checkApprox name (expected, actual) =
    Harness.check name (approx (expected, actual))
  fun checkApproxTol tol name (expected, actual) =
    Harness.check name (approxTol tol (expected, actual))

  (* Training accuracy of a classifier over a labelled dataset. *)
  fun classifierAccuracy tree { features, labels } =
    let
      val n = List.length labels
      val correct =
        ListPair.foldl
          (fn (x, y, acc) => if T.predictClass tree x = y then acc + 1 else acc)
          0 (features, labels)
    in
      if n = 0 then 0.0 else real correct / real n
    end

  (* ---- fixtures ---- *)

  (* A 1-D linearly separable problem: x <= 2 -> class 0, x >= 3 -> class 1.
     A single threshold split (midpoint 2.5) separates the two classes. *)
  val sepFeatures =
    [ [0.0], [1.0], [2.0], [3.0], [4.0], [5.0] ]
  val sepLabels = [ 0, 0, 0, 1, 1, 1 ]

  (* A 2-D problem requiring two splits: an XOR-free quadrant rule. Class is 1
     when both features exceed 5, else 0 -- pure under an axis-aligned tree of
     depth 2. *)
  val gridFeatures =
    [ [1.0, 1.0], [2.0, 8.0], [8.0, 2.0], [9.0, 9.0]
    , [3.0, 1.0], [1.0, 7.0], [7.0, 3.0], [8.0, 8.0] ]
  val gridLabels = [ 0, 0, 0, 1, 0, 0, 0, 1 ]

  (* A regression target that is exactly a step function of x0:
       x0 <  5 -> 10.0
       x0 >= 5 -> 20.0  *)
  val stepFeatures =
    [ [1.0], [2.0], [4.0], [6.0], [8.0], [9.0] ]
  val stepTargets = [ 10.0, 10.0, 10.0, 20.0, 20.0, 20.0 ]
end
