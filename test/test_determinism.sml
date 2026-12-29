(* test_determinism.sml -- the same dataset always yields the same tree.

   CART here is fully deterministic: candidate thresholds are midpoints of
   sorted unique feature values, and ties in the best-split score are broken
   by lowest feature index then lowest threshold. So fitting twice must
   produce structurally identical trees, and predictions must agree exactly on
   every probe point. We verify by comparing predictions across a grid of
   probes (structural tree equality is not observable through the opaque type,
   so we compare its observable behavior plus depth/leaf counts). *)

structure DeterminismTests =
struct
  open Support
  structure T = DecisionTree

  (* Probe points spanning the fixtures' feature ranges. *)
  val probes1d =
    [ [~1.0], [0.0], [0.5], [2.0], [2.5], [3.0], [4.999], [5.0], [10.0] ]
  val probes2d =
    [ [0.0, 0.0], [5.0, 5.0], [6.0, 6.0], [9.0, 1.0]
    , [1.0, 9.0], [8.0, 8.0], [4.0, 4.0], [10.0, 10.0] ]

  fun sameTreeClass (a, b) probes =
    List.all (fn x => T.predictClass a x = T.predictClass b x) probes
  fun sameTreeReg (a, b) probes =
    List.all (fn x => approx (T.predict a x, T.predict b x)) probes

  fun run () =
    let
      val p : T.params = { maxDepth = 6, minSplit = 2 }

      val () = Harness.section "classifier is reproducible"
      val c1 = T.fitClassifier p { features = gridFeatures, labels = gridLabels }
      val c2 = T.fitClassifier p { features = gridFeatures, labels = gridLabels }
      val () = Harness.check "same predictions across probes (grid)"
                 (sameTreeClass (c1, c2) probes2d)
      val () = Harness.checkInt "same depth (grid)" (T.depth c1, T.depth c2)
      val () = Harness.checkInt "same leaf count (grid)" (T.numLeaves c1, T.numLeaves c2)

      val s1 = T.fitClassifier p { features = sepFeatures, labels = sepLabels }
      val s2 = T.fitClassifier p { features = sepFeatures, labels = sepLabels }
      val () = Harness.check "same predictions across probes (separable)"
                 (sameTreeClass (s1, s2) probes1d)

      val () = Harness.section "regressor is reproducible"
      val r1 = T.fitRegressor p { features = stepFeatures, targets = stepTargets }
      val r2 = T.fitRegressor p { features = stepFeatures, targets = stepTargets }
      val () = Harness.check "same predictions across probes (step)"
                 (sameTreeReg (r1, r2) probes1d)
      val () = Harness.checkInt "same depth (step)" (T.depth r1, T.depth r2)
      val () = Harness.checkInt "same leaf count (step)" (T.numLeaves r1, T.numLeaves r2)

      val () = Harness.section "tie-break: lowest feature index, lowest threshold"
      (* Two features carry identical separating information; the deterministic
         rule must pick feature index 0. We can observe this: a probe that
         differs only in feature 0 vs feature 1 placement flips with the
         chosen feature. Both copies must agree (already covered), and the
         classifier must still be perfect, confirming a real split was made. *)
      val tieFeatures =
        [ [0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0] ]
      val tieLabels = [ 0, 0, 1, 1 ]
      val t1 = T.fitClassifier p { features = tieFeatures, labels = tieLabels }
      val t2 = T.fitClassifier p { features = tieFeatures, labels = tieLabels }
      val () = checkApprox "tie-break accuracy = 1.0"
                 (1.0, classifierAccuracy t1 { features = tieFeatures, labels = tieLabels })
      val () = Harness.check "tie-break reproducible"
                 (sameTreeClass (t1, t2)
                    [ [0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.0, 0.0], [1.0, 1.0] ])

      val () = Harness.section "tie-break holds when equal scores round differently"
      (* In each dataset the best splits on feature 0 and on feature 1 have the
         same score as exact numbers but not as reals. Feature 0 must win; the
         probe is a point where the two stumps disagree. *)
      val stump : T.params = { maxDepth = 1, minSplit = 2 }
      fun rotations xs =
        List.tabulate (List.length xs, fn k => List.drop (xs, k) @ List.take (xs, k))
      fun everyOrder f rows = List.all (f o ListPair.unzip) (rotations rows)
      val giniRows =
        ListPair.zip
          ([ [2.0,0.0], [1.0,2.0], [1.0,1.0], [2.0,1.0], [1.0,0.0], [0.0,0.0] ],
           [ 2, 1, 0, 0, 0, 1 ])
      val () = Harness.check "gini: feature 0 wins in every rotation of the rows"
                 (everyOrder
                    (fn (fs, ls) =>
                       T.predictClass (T.fitClassifier stump { features = fs, labels = ls })
                         [0.0, 0.0] = 1)
                    giniRows)
      val entropyRows =
        ListPair.zip
          ([ [1.0,1.0], [1.0,0.0], [2.0,1.0], [2.0,2.0], [2.0,2.0] ],
           [ 0, 1, 2, 1, 1 ])
      val () = Harness.check "entropy: feature 0 wins in every rotation of the rows"
                 (everyOrder
                    (fn (fs, ls) =>
                       T.predictClass
                         (T.fitClassifierWith T.Entropy stump { features = fs, labels = ls })
                         [0.0, 2.0] = 0)
                    entropyRows)
      val varianceRows =
        ListPair.zip
          ([ [1.0,0.0], [1.0,2.0], [2.0,1.0], [2.0,0.0], [2.0,2.0] ],
           [ 0.7, 0.7, 0.3, 0.3, 0.7 ])
      val () = Harness.check "variance: feature 0 wins in every rotation of the rows"
                 (everyOrder
                    (fn (fs, ys) =>
                       approx (0.7, T.predict (T.fitRegressor stump { features = fs, targets = ys })
                                      [0.0, 0.0]))
                    varianceRows)
    in
      ()
    end
end
