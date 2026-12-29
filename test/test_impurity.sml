(* test_impurity.sml -- the exposed impurity helpers: Gini, entropy, variance.

   These are the building blocks of the split criterion. All comparisons use
   the epsilon helpers from Support: impurities are floating point and must
   never be compared via stringified reals. *)

structure ImpurityTests =
struct
  open Support
  structure T = DecisionTree

  val ln = Math.ln

  fun run () =
    let
      val () = Harness.section "gini"
      (* Pure node: a single class -> impurity 0. *)
      val () = checkApprox "gini pure = 0" (0.0, T.gini [5])
      val () = checkApprox "gini all-one-class (with zeros) = 0"
                 (0.0, T.gini [0, 7, 0])
      (* Even two-class split: 1 - (0.5^2 + 0.5^2) = 0.5. *)
      val () = checkApprox "gini 50/50 = 0.5" (0.5, T.gini [4, 4])
      (* Three even classes: 1 - 3*(1/3)^2 = 2/3. *)
      val () = checkApprox "gini thirds = 2/3"
                 (2.0 / 3.0, T.gini [2, 2, 2])
      (* 75/25: 1 - (0.75^2 + 0.25^2) = 0.375. *)
      val () = checkApprox "gini 75/25 = 0.375" (0.375, T.gini [3, 1])
      (* Empty input is impurity 0 (degenerate node). *)
      val () = checkApprox "gini empty = 0" (0.0, T.gini [])
      val () = checkApprox "gini all-zero = 0" (0.0, T.gini [0, 0])

      val () = Harness.section "entropy (nats)"
      val () = checkApprox "entropy pure = 0" (0.0, T.entropy [10])
      (* 50/50 -> ln 2 nats. *)
      val () = checkApprox "entropy 50/50 = ln 2" (ln 2.0, T.entropy [3, 3])
      (* Uniform over 4 classes -> ln 4 nats. *)
      val () = checkApprox "entropy quarters = ln 4"
                 (ln 4.0, T.entropy [1, 1, 1, 1])
      val () = checkApprox "entropy empty = 0" (0.0, T.entropy [])
      val () = checkApprox "entropy with zeros ignores them"
                 (ln 2.0, T.entropy [0, 5, 5, 0])

      val () = Harness.section "class counts outside the usual range"
      fun refused f counts =
        (ignore (f counts : real); false)
        handle T.InvalidData _ => true | _ => false
      val () = Harness.check "gini refuses a negative count" (refused T.gini [~1, 3])
      val () = Harness.check "entropy refuses a negative count"
                 (refused T.entropy [3, ~1])
      val () = Harness.check "negative counts summing to zero are refused"
                 (refused T.gini [~2, 2])
      (* the total does not fit a 32-bit int *)
      val big = 2147483647
      fun value f counts = f counts handle Overflow => ~1.0
      val () = checkApprox "gini of two huge equal counts = 0.5"
                 (0.5, value T.gini [big, big])
      val () = checkApprox "entropy of two huge equal counts = ln 2"
                 (ln 2.0, value T.entropy [big, big])

      val () = Harness.section "variance (population)"
      val () = checkApprox "variance constant = 0"
                 (0.0, T.variance [7.0, 7.0, 7.0])
      val () = checkApprox "variance empty = 0" (0.0, T.variance [])
      val () = checkApprox "variance singleton = 0" (0.0, T.variance [42.0])
      (* [0,2,4,6] mean 3, deviations -3,-1,1,3 -> sumsq 20 / 4 = 5. *)
      val () = checkApprox "variance [0,2,4,6] = 5"
                 (5.0, T.variance [0.0, 2.0, 4.0, 6.0])
      (* [1,2,3,4,5] mean 3 -> var = 2. *)
      val () = checkApprox "variance [1..5] = 2"
                 (2.0, T.variance [1.0, 2.0, 3.0, 4.0, 5.0])
    in
      ()
    end
end
