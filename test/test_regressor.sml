(* test_regressor.sml -- fitting and predicting regression trees.

   Guarantees: a constant target returns that constant everywhere; a clean
   step function is recovered exactly (leaf = mean of its targets); the
   `maxDepth` bound holds; and degenerate inputs raise. Targets are real, so
   every comparison uses the epsilon helpers. *)

structure RegressorTests =
struct
  open Support
  structure T = DecisionTree

  fun run () =
    let
      val deep : T.params = { maxDepth = 8, minSplit = 2 }

      val () = Harness.section "constant target -> that constant"
      val constTree = T.fitRegressor deep
                        { features = [[0.0],[1.0],[2.0],[3.0]]
                        , targets = [4.2, 4.2, 4.2, 4.2] }
      val () = checkApprox "predict const at seen x" (4.2, T.predict constTree [1.0])
      val () = checkApprox "predict const at unseen x" (4.2, T.predict constTree [99.0])
      (* A pure node cannot improve, so the tree is a single leaf. *)
      val () = Harness.checkInt "constant target -> single leaf" (1, T.numLeaves constTree)
      val () = Harness.checkInt "constant target -> depth 0" (0, T.depth constTree)

      val () = Harness.section "step function recovered exactly"
      val step = T.fitRegressor deep { features = stepFeatures, targets = stepTargets }
      val () = checkApprox "step low side = 10.0" (10.0, T.predict step [1.0])
      val () = checkApprox "step low boundary = 10.0" (10.0, T.predict step [4.0])
      val () = checkApprox "step high side = 20.0" (20.0, T.predict step [9.0])
      val () = checkApprox "step high boundary = 20.0" (20.0, T.predict step [6.0])
      (* The split at midpoint 5.0 separates the two levels in one cut. *)
      val () = Harness.checkInt "step tree depth = 1" (1, T.depth step)

      val () = Harness.section "leaf predicts mean of its targets"
      (* A single unsplittable node (all features identical) -> mean target. *)
      val meanLeaf = T.fitRegressor deep
                       { features = [[0.0],[0.0],[0.0],[0.0]]
                       , targets = [1.0, 2.0, 3.0, 4.0] }
      val () = checkApprox "mean of [1,2,3,4] = 2.5" (2.5, T.predict meanLeaf [0.0])

      val () = Harness.section "maxDepth bound is honored"
      val stump = T.fitRegressor { maxDepth = 0, minSplit = 2 }
                    { features = stepFeatures, targets = stepTargets }
      val () = Harness.checkInt "maxDepth 0 -> depth 0" (0, T.depth stump)
      (* Stump predicts the global mean of [10,10,10,20,20,20] = 15. *)
      val () = checkApprox "stump = global mean 15.0" (15.0, T.predict stump [1.0])
      val deepStep = T.fitRegressor { maxDepth = 3, minSplit = 2 }
                       { features = stepFeatures, targets = stepTargets }
      val () = Harness.check "maxDepth 3 -> depth <= 3" (T.depth deepStep <= 3)

      val () = Harness.section "invalid data raises"
      val () = Harness.checkRaises "empty regression dataset raises"
                 (fn () => T.fitRegressor deep { features = [], targets = [] })
      val () = Harness.checkRaises "regression feature/target mismatch raises"
                 (fn () => T.fitRegressor deep
                             { features = [[1.0],[2.0]], targets = [1.0] })
      fun badTargets name ys =
        Harness.check name
          ((ignore (T.fitRegressor deep { features = [[0.0],[1.0]], targets = ys }); false)
           handle T.InvalidData _ => true | _ => false)
      val () = badTargets "NaN target raises InvalidData" [0.0 / 0.0, 1.0]
      val () = badTargets "infinite target raises InvalidData" [1.0, Real.posInf]

      val () = Harness.section "purity is equality of targets, not zero variance"
      (* The computed mean of three 0.1s is not 0.1, so their computed variance
         is not zero. *)
      val tenths = T.fitRegressor deep
                     { features = [[0.0],[1.0],[2.0]], targets = [0.1, 0.1, 0.1] }
      val () = Harness.checkInt "three equal targets -> single leaf" (1, T.numLeaves tenths)
      val () = checkApprox "and they predict that target" (0.1, T.predict tenths [1.0])
      val near = T.fitRegressor deep
                   { features = [[0.0],[1.0],[2.0]], targets = [0.1, 0.1, 0.2] }
      val () = Harness.checkInt "one different target -> two leaves" (2, T.numLeaves near)

      val () = Harness.section "predictClass rounds exact halves to even"
      fun rounded y =
        T.predictClass (T.fitRegressor deep { features = [[0.0]], targets = [y] }) [0.0]
      fun rounds (name, y, expected) = Harness.checkInt name (expected, rounded y)
      val () = List.app rounds
        [ ("0.5 -> 0", 0.5, 0), ("1.5 -> 2", 1.5, 2), ("2.5 -> 2", 2.5, 2),
          ("-0.5 -> 0", ~0.5, 0), ("-1.5 -> -2", ~1.5, ~2), ("-2.5 -> -2", ~2.5, ~2),
          ("2.51 -> 3", 2.51, 3), ("-2.49 -> -2", ~2.49, ~2),
          ("smallest 32-bit int", ~2147483648.3, ~2147483648) ]
    in
      ()
    end
end
