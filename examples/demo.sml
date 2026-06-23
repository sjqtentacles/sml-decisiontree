(* demo.sml

   A tour of `sml-decisiontree`: fits a small classification tree and a small
   regression tree, then prints their predictions and structure. The output is
   fully deterministic and byte-identical across MLton and Poly/ML -- no
   clocks, no randomness.

   Build and run with `make example`. *)

structure T = DecisionTree

fun line s = print (s ^ "\n")

(* Real formatting that is byte-identical across compilers (fixed decimals,
   always a decimal point; leading "-" instead of SML's "~"). *)
fun fmt k x =
  let val s = Real.fmt (StringCvt.FIX (SOME k)) x
  in if String.isPrefix "~" s then "-" ^ String.extract (s, 1, NONE) else s end

fun feats xs = "[" ^ String.concatWith ", " (List.map (fmt 1) xs) ^ "]"

val () = line "=== sml-decisiontree demo ====================================="
val () = line ""

(* ---- classification: a 2-D quadrant rule ----
   class 1 iff both features exceed 5, else class 0. *)
val clsFeatures =
  [ [1.0, 1.0], [2.0, 8.0], [8.0, 2.0], [9.0, 9.0]
  , [3.0, 1.0], [1.0, 7.0], [7.0, 3.0], [8.0, 8.0] ]
val clsLabels = [ 0, 0, 0, 1, 0, 0, 0, 1 ]

val clf = T.fitClassifier { maxDepth = 4, minSplit = 2 }
            { features = clsFeatures, labels = clsLabels }

val () = line "Classification tree  (class 1 iff x0 > 5 and x1 > 5)"
val () = line ("  fitted depth = " ^ Int.toString (T.depth clf)
               ^ ",  leaves = " ^ Int.toString (T.numLeaves clf))
val () = line "  predictions:"
val () =
  List.app
    (fn x =>
       line ("    " ^ feats x ^ " -> class " ^ Int.toString (T.predictClass clf x)))
    [ [9.0, 9.0], [1.0, 1.0], [9.0, 1.0], [4.0, 9.0], [6.0, 6.0] ]
val () = line ""

(* ---- regression: a step function recovered exactly ---- *)
val regFeatures = [ [1.0], [2.0], [4.0], [6.0], [8.0], [9.0] ]
val regTargets  = [ 10.0, 10.0, 10.0, 20.0, 20.0, 20.0 ]

val reg = T.fitRegressor { maxDepth = 4, minSplit = 2 }
            { features = regFeatures, targets = regTargets }

val () = line "Regression tree  (step: x0 < 5 -> 10, x0 >= 5 -> 20)"
val () = line ("  fitted depth = " ^ Int.toString (T.depth reg)
               ^ ",  leaves = " ^ Int.toString (T.numLeaves reg))
val () = line "  predictions:"
val () =
  List.app
    (fn x => line ("    " ^ feats x ^ " -> " ^ fmt 1 (T.predict reg x)))
    [ [0.0], [3.0], [4.0], [6.0], [7.0], [100.0] ]
val () = line ""

(* ---- impurity helpers ---- *)
val () = line "Impurity helpers"
val () = line ("  gini    [4, 4]       = " ^ fmt 4 (T.gini [4, 4]))
val () = line ("  entropy [1,1,1,1]    = " ^ fmt 4 (T.entropy [1, 1, 1, 1]) ^ "  (= ln 4)")
val () = line ("  variance [0,2,4,6]   = " ^ fmt 4 (T.variance [0.0, 2.0, 4.0, 6.0]))
val () = line ""
val () = line "==============================================================="
