(* test_classifier.sml -- fitting and predicting classification trees.

   The headline guarantees: a pure/linearly-separable dataset reaches 100%
   training accuracy, the `maxDepth` bound is honored, leaves predict the
   plurality class (ties to the lowest label), and degenerate inputs raise
   `InvalidData`. Class predictions are exact integers via `predictClass`;
   `predict` returns the class as a real and is compared with a tolerance. *)

structure ClassifierTests =
struct
  open Support
  structure T = DecisionTree

  fun run () =
    let
      val deep : T.params = { maxDepth = 8, minSplit = 2 }

      val () = Harness.section "linearly separable -> 100% accuracy"
      val sep = T.fitClassifier deep { features = sepFeatures, labels = sepLabels }
      val () = checkApprox "separable training accuracy = 1.0"
                 (1.0, classifierAccuracy sep { features = sepFeatures, labels = sepLabels })
      (* The boundary is the midpoint 2.5: 2.0 -> class 0, 3.0 -> class 1. *)
      val () = Harness.checkInt "predictClass [2.0] = 0" (0, T.predictClass sep [2.0])
      val () = Harness.checkInt "predictClass [3.0] = 1" (1, T.predictClass sep [3.0])
      (* A single split suffices, so the tree is depth 1 with two leaves. *)
      val () = Harness.checkInt "separable tree depth = 1" (1, T.depth sep)
      val () = Harness.checkInt "separable tree leaves = 2" (2, T.numLeaves sep)
      val () = checkApprox "predict returns class as real"
                 (1.0, T.predict sep [4.0])

      val () = Harness.section "2-D grid problem -> 100% accuracy"
      val grid = T.fitClassifier deep { features = gridFeatures, labels = gridLabels }
      val () = checkApprox "grid training accuracy = 1.0"
                 (1.0, classifierAccuracy grid { features = gridFeatures, labels = gridLabels })

      val () = Harness.section "maxDepth bound is honored"
      (* Force a stump: depth 0 means the root is already a leaf. *)
      val stump = T.fitClassifier { maxDepth = 0, minSplit = 2 }
                    { features = sepFeatures, labels = sepLabels }
      val () = Harness.checkInt "maxDepth 0 -> depth 0" (0, T.depth stump)
      val () = Harness.checkInt "maxDepth 0 -> single leaf" (1, T.numLeaves stump)
      (* A depth-0 stump predicts the plurality class; here 0 and 1 tie 3-3,
         broken to the lowest label 0. *)
      val () = Harness.checkInt "stump predicts plurality (tie -> 0)"
                 (0, T.predictClass stump [4.0])
      val bounded = T.fitClassifier { maxDepth = 1, minSplit = 2 }
                      { features = gridFeatures, labels = gridLabels }
      val () = Harness.check "maxDepth 1 -> depth <= 1" (T.depth bounded <= 1)

      val () = Harness.section "minSplit stops growth"
      (* With minSplit larger than the dataset, the root cannot split. *)
      val noSplit = T.fitClassifier { maxDepth = 8, minSplit = 100 }
                      { features = sepFeatures, labels = sepLabels }
      val () = Harness.checkInt "minSplit > n -> single leaf" (1, T.numLeaves noSplit)

      val () = Harness.section "plurality leaf with a clear majority"
      val major = T.fitClassifier { maxDepth = 0, minSplit = 2 }
                    { features = [[0.0],[0.0],[0.0],[0.0],[0.0]]
                    , labels = [5, 5, 5, 7, 5] }
      val () = Harness.checkInt "majority class wins" (5, T.predictClass major [0.0])

      val () = Harness.section "invalid data raises"
      val () = Harness.checkRaises "empty dataset raises"
                 (fn () => T.fitClassifier deep { features = [], labels = [] })
      val () = Harness.checkRaises "ragged rows raise"
                 (fn () => T.fitClassifier deep
                             { features = [[1.0, 2.0], [3.0]], labels = [0, 1] })
      val () = Harness.checkRaises "feature/label mismatch raises"
                 (fn () => T.fitClassifier deep
                             { features = [[1.0], [2.0]], labels = [0] })
      (* like checkRaises, but only the documented exception counts *)
      fun invalid name f =
        Harness.check name ((ignore (f ()); false) handle T.InvalidData _ => true | _ => false)
      val nan = 0.0 / 0.0
      val () = invalid "NaN feature raises InvalidData"
                 (fn () => T.fitClassifier deep { features = [[nan], [1.0]], labels = [0, 1] })
      val () = invalid "single NaN row raises InvalidData"
                 (fn () => T.fitClassifier deep { features = [[1.0, nan]], labels = [0] })

      val () = Harness.section "predict checks the sample length"
      val () = invalid "empty sample raises InvalidData" (fn () => T.predict sep [])
      val () = invalid "long sample raises InvalidData" (fn () => T.predict sep [5.0, 1.0])
      val () = invalid "predictClass of a short sample raises InvalidData"
                 (fn () => T.predictClass grid [9.0])
      val leaf = T.fitClassifier deep { features = [[1.0, 2.0]], labels = [3] }
      val () = invalid "a single-leaf tree checks it too" (fn () => T.predictClass leaf [1.0])
      val () = Harness.checkInt "right length still predicts" (3, T.predictClass leaf [0.0, 0.0])

      val () = Harness.section "distinct feature values are always separable"
      fun pair name (a, b) =
        let val t = T.fitClassifier deep { features = [[b], [a]], labels = [1, 0] }
        in Harness.check name
             (T.numLeaves t = 2 andalso T.predictClass t [a] = 0
              andalso T.predictClass t [b] = 1)
        end
      val ulp = Math.pow (2.0, ~52.0)
      val () = pair "neighbouring reals, midpoint rounds down" (1.0, 1.0 + ulp)
      val () = pair "neighbouring reals, midpoint rounds up" (1.0 + ulp, 1.0 + 2.0 * ulp)
      val () = pair "sum overflows" (1E308, 1.5E308)
      val () = pair "negative sum overflows" (~1.5E308, ~1E308)
      val () = pair "upper value infinite" (0.0, Real.posInf)
      val () = pair "lower value infinite" (Real.negInf, 0.0)
      val () = pair "both values infinite" (Real.negInf, Real.posInf)

      val () = Harness.section "entropy criterion also separates"
      val sepE = T.fitClassifierWith T.Entropy deep
                   { features = sepFeatures, labels = sepLabels }
      val () = checkApprox "entropy-fit accuracy = 1.0"
                 (1.0, classifierAccuracy sepE { features = sepFeatures, labels = sepLabels })
    in
      ()
    end
end
