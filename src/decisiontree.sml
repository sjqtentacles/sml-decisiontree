(* decisiontree.sml

   A pure CART implementation. The library exposes one structure,
   `DecisionTree :> DECISION_TREE`. See `decisiontree.sig` for the contract.

   Design notes:
     - Samples are stored as `real vector` for O(1) feature access, paired
       with their label/target. Internally a node holds a list of indexed
       samples; splitting partitions that list.
     - Classification and regression share the same tree-growing skeleton,
       parameterised over a "node summary" (the leaf prediction) and an
       "impurity of a sample set" function. We grow two concrete trees but
       reuse the split-search logic via higher-order functions.
     - Sorting uses a Basis-only merge sort on lists (no `ListMergeSort`,
       which is non-portable), stable and deterministic.
     - All arithmetic is on Basis `real`/`int`; nothing here observes the
       clock, randomness, the environment, or threads, so output is
       byte-identical under MLton and Poly/ML. *)

structure DecisionTree :> DECISION_TREE =
struct
  type params = { maxDepth : int, minSplit : int }

  exception InvalidData of string

  datatype criterion = Gini | Entropy

  (* A node either predicts a value (leaf) or splits on (feature, threshold),
     sending feature <= threshold to the left child. The stored `value` lets
     every node act as a fallback prediction. *)
  datatype node =
      Leaf of real
    | Branch of { feature : int, threshold : real, value : real,
                  left : node, right : node }

  (* `dim` is the feature dimension the tree was fitted on. *)
  type tree = { dim : int, root : node }

  (* ---- Basis-only stable merge sort on lists ---- *)

  fun mergeSort cmp xs =
    let
      fun merge ([], ys) = ys
        | merge (xs, []) = xs
        | merge (x :: xs', y :: ys') =
            (case cmp (x, y) of
                 GREATER => y :: merge (x :: xs', ys')
               | _       => x :: merge (xs', y :: ys'))   (* LESS/EQUAL: stable *)
      fun split [] = ([], [])
        | split [x] = ([x], [])
        | split (x :: y :: rest) =
            let val (a, b) = split rest in (x :: a, y :: b) end
      fun sort [] = []
        | sort [x] = [x]
        | sort ys =
            let val (a, b) = split ys
            in merge (sort a, sort b) end
    in
      sort xs
    end

  (* ---- impurity helpers (exposed) ---- *)

  (* The total of per-class counts, summed as a real because it may exceed
     MLton's 32-bit int. *)
  fun countTotal counts =
    if List.exists (fn c => c < 0) counts
    then raise InvalidData "negative class count"
    else List.foldl (fn (c, acc) => acc + real c) 0.0 counts

  fun gini counts =
    let
      val t = countTotal counts
    in
      if t <= 0.0 then 0.0
      else
        let
          val sq =
            List.foldl
              (fn (c, acc) => let val p = real c / t in acc + p * p end)
              0.0 counts
        in
          1.0 - sq
        end
    end

  fun entropy counts =
    let
      val t = countTotal counts
    in
      if t <= 0.0 then 0.0
      else
        List.foldl
          (fn (c, acc) =>
             if c <= 0 then acc
             else let val p = real c / t in acc - p * Math.ln p end)
          0.0 counts
    end

  fun mean xs =
    case xs of
        [] => 0.0
      | _  =>
        let
          val (s, n) =
            List.foldl (fn (x, (s, n)) => (s + x, n + 1)) (0.0, 0) xs
        in
          s / real n
        end

  fun variance xs =
    case xs of
        [] => 0.0
      | _ =>
        let
          val m = mean xs
          val (s, n) =
            List.foldl
              (fn (x, (s, n)) => let val d = x - m in (s + d * d, n + 1) end)
              (0.0, 0) xs
        in
          s / real n
        end

  (* ---- dataset validation ---- *)

  (* NaN has no place in the feature order, so it is refused here. Infinite
     feature values are ordered and are fine. *)
  fun validate (features, n) =
    let
      val rows = List.length features
    in
      if rows = 0 then raise InvalidData "empty dataset"
      else if rows <> n then raise InvalidData "feature/label count mismatch"
      else
        let
          val dim =
            case features of
                (r :: _) => List.length r
              | [] => 0
        in
          if List.exists (fn r => List.length r <> dim) features
          then raise InvalidData "ragged feature rows"
          else if List.exists (List.exists Real.isNan) features
          then raise InvalidData "NaN feature value"
          else dim
        end
    end

  (* A sample carries its feature vector and a target real. For classifiers we
     also keep the integer label so a leaf can vote; we encode it alongside. *)
  type sample = { x : real vector, y : real, lbl : int }

  fun featOf ({ x, ... } : sample) i = Vector.sub (x, i)

  (* ---- generic split search ----

     We pick the split minimising the weighted child impurity, breaking ties
     by lowest feature index then lowest threshold. Returns NONE when no split
     puts samples on both sides. *)

  (* A threshold t with a <= t < b, for a < b, so that it separates them: the
     midpoint when rounding allows. The sum may overflow, and the midpoint of
     neighbouring reals may round up to b; with an infinite end there may be no
     midpoint at all, and then a itself serves. *)
  fun midpoint (a, b) =
    let
      fun separates t = a <= t andalso t < b
      val m = (a + b) / 2.0
      val halves = a / 2.0 + b / 2.0
    in
      if separates m then m else if separates halves then halves else a
    end

  fun candidateThresholds (samples, i) =
    let
      val vals = List.map (fn s => featOf s i) samples
      val sorted = mergeSort Real.compare vals
      (* unique adjacent values *)
      fun uniq [] = []
        | uniq [x] = [x]
        | uniq (x :: y :: rest) =
            if Real.== (x, y) then uniq (y :: rest) else x :: uniq (y :: rest)
      val us = uniq sorted
      (* midpoints of consecutive unique values *)
      fun midpoints (a :: b :: rest) = midpoint (a, b) :: midpoints (b :: rest)
        | midpoints _ = []
    in
      midpoints us
    end

  fun partitionBy (samples, i, thr) =
    List.partition (fn s => featOf s i <= thr) samples

  (* Scoring. A scorer is applied to a node's samples and gives
       score (left, right) - the score of a candidate split of that node;
       better (s, s')      - whether s is a strict improvement on s'.
     Scores that are mathematically equal must not count as an improvement
     because of rounding, or the tie-break (and with it the independence from
     row order) is lost. *)

  (* Weighted child impurity in floating point. Differences below 1e-12 of the
     node's own impurity, which bounds every score, are rounding noise. *)
  fun realScorer impurity samples =
    let
      val nReal = real (List.length samples)
      val whole = impurity samples
      val noise = if Real.isFinite whole then 1E~12 * whole else 0.0
    in
      { score = fn (left, right) =>
          (real (List.length left) * impurity left
           + real (List.length right) * impurity right) / nReal,
        better = fn (sc : real, best) => sc < best - noise }
    end

  (* Find the best (feature, threshold). Ties are broken by lowest feature
     index then lowest threshold (we scan in that order and only replace on a
     strict improvement). *)
  fun bestSplit scorer (samples, dim) =
    let
      val { score, better } = scorer samples
      (* fold over features 0..dim-1, then thresholds within each *)
      fun overThresholds (i, thrs, best) =
        case thrs of
            [] => best
          | thr :: rest =>
              let
                val (left, right) = partitionBy (samples, i, thr)
              in
                if List.null left orelse List.null right then
                  overThresholds (i, rest, best)
                else
                  let
                    val sc = score (left, right)
                    val best' =
                      case best of
                          NONE => SOME (sc, i, thr, left, right)
                        | SOME (bsc, _, _, _, _) =>
                            if better (sc, bsc) then SOME (sc, i, thr, left, right)
                            else best
                  in
                    overThresholds (i, rest, best')
                  end
              end
      fun overFeatures (i, best) =
        if i >= dim then best
        else
          let
            val thrs = candidateThresholds (samples, i)
            val best' = overThresholds (i, thrs, best)
          in
            overFeatures (i + 1, best')
          end
    in
      case overFeatures (0, NONE) of
          NONE => NONE
        | SOME (_, i, thr, left, right) => SOME (i, thr, left, right)
    end

  (* ---- generic grower ----

     `leafValue samples`  -> the real a leaf predicts.
     `scorer samples`     -> how to score this node's splits (see above).
     `isPure samples`     -> true when no split can help (all one class /
                             all one target). *)
  fun grow { leafValue, scorer, isPure } (params : params) =
    let
      val { maxDepth, minSplit } = params
      fun build (samples, depth) =
        let
          val v = leafValue samples
          val n = List.length samples
        in
          if depth >= maxDepth orelse n < minSplit orelse isPure samples then
            Leaf v
          else
            case bestSplit scorer (samples, vecDim samples) of
                NONE => Leaf v
              | SOME (i, thr, left, right) =>
                  Branch { feature = i, threshold = thr, value = v,
                           left = build (left, depth + 1),
                           right = build (right, depth + 1) }
        end
    in
      build
    end
  and vecDim samples =
    case samples of
        ({ x, ... } : sample) :: _ => Vector.length x
      | [] => 0

  (* ---- classification ---- *)

  (* Per-class counts as an association list (label, count), used both for
     impurity and for plurality voting. *)
  fun classCounts samples =
    let
      fun bump (lbl, alist) =
        let
          fun go [] = [(lbl, 1)]
            | go ((l, c) :: rest) =
                if l = lbl then (l, c + 1) :: rest else (l, c) :: go rest
        in
          go alist
        end
    in
      List.foldl (fn (s : sample, a) => bump (#lbl s, a)) [] samples
    end

  (* Plurality label, ties broken by the lowest label. *)
  fun pluralityLabel samples =
    let
      val counts = classCounts samples
    in
      case counts of
          [] => 0
        | (l0, c0) :: rest =>
            #1 (List.foldl
                  (fn ((l, c), (bl, bc)) =>
                     if c > bc orelse (c = bc andalso l < bl)
                     then (l, c) else (bl, bc))
                  (l0, c0) rest)
    end

  fun entropyOf samples = entropy (List.map #2 (classCounts samples))

  (* Gini scores are ratios of integers, so compare them exactly. With SL, SR
     the sums of squared class counts, the weighted child impurity is
     1 - (SL/nl + SR/nr) / n; smaller impurity is a larger SL/nl + SR/nr, kept
     as the fraction (SL*nr + SR*nl, nl*nr). *)
  fun giniScorer _ =
    let
      fun side samples =
        List.foldl
          (fn ((_, c), (n, s)) =>
             let val c = IntInf.fromInt c
             in (IntInf.+ (n, c), IntInf.+ (s, IntInf.* (c, c))) end)
          (IntInf.fromInt 0, IntInf.fromInt 0) (classCounts samples)
    in
      { score = fn (left, right) =>
          let
            val (nl, sl) = side left
            val (nr, sr) = side right
          in
            (IntInf.+ (IntInf.* (sl, nr), IntInf.* (sr, nl)), IntInf.* (nl, nr))
          end,
        better = fn ((num, den), (num', den')) =>
          IntInf.> (IntInf.* (num, den'), IntInf.* (num', den)) }
    end

  fun classIsPure samples =
    case classCounts samples of
        [] => true
      | [_] => true
      | _ => false

  fun mkSamplesClass (features, labels) =
    ListPair.map
      (fn (row, lbl) =>
         { x = Vector.fromList row, y = real lbl, lbl = lbl })
      (features, labels)

  fun fitClassifierWith crit params { features, labels } =
    let
      val dim = validate (features, List.length labels)
      val samples = mkSamplesClass (features, labels)
      fun leafValue ss = real (pluralityLabel ss)
      val root =
        case crit of
            Gini =>
              grow { leafValue = leafValue, scorer = giniScorer,
                     isPure = classIsPure } params (samples, 0)
          | Entropy =>
              grow { leafValue = leafValue, scorer = realScorer entropyOf,
                     isPure = classIsPure } params (samples, 0)
    in
      { dim = dim, root = root }
    end

  fun fitClassifier params data = fitClassifierWith Gini params data

  (* ---- regression ---- *)

  fun targetsOf samples = List.map (fn (s : sample) => #y s) samples

  fun regImpurity samples = variance (targetsOf samples)

  (* Compare the targets themselves: the computed variance of equal reals is
     not always 0.0, because their computed mean may be off by a rounding. *)
  fun regIsPure samples =
    case targetsOf samples of
        [] => true
      | y :: ys => List.all (fn y' => Real.== (y, y')) ys

  fun mkSamplesReg (features, targets) =
    ListPair.map
      (fn (row, t) => { x = Vector.fromList row, y = t, lbl = 0 })
      (features, targets)

  fun fitRegressor params { features, targets } =
    let
      val dim = validate (features, List.length targets)
      val () = if List.all Real.isFinite targets then ()
               else raise InvalidData "NaN or infinite target"
      val samples = mkSamplesReg (features, targets)
    in
      { dim = dim,
        root = grow { leafValue = fn ss => mean (targetsOf ss),
                      scorer = realScorer regImpurity,
                      isPure = regIsPure }
                    params (samples, 0) }
    end

  (* ---- prediction ---- *)

  fun predict ({ dim, root } : tree) x =
    let
      val v = Vector.fromList x
      val () = if Vector.length v = dim then ()
               else raise InvalidData "sample length differs from the feature dimension"
      fun walk (Leaf value) = value
        | walk (Branch { feature, threshold, left, right, ... }) =
            if Vector.sub (v, feature) <= threshold then walk left
            else walk right
    in
      walk root
    end

  (* Exact halves go to the even neighbour. `Real.round` should do that, but
     Poly/ML 5.9.2 rounds them up on arm64. *)
  fun predictClass tree x =
    let
      val v = predict tree x
      val n = Real.trunc v
      val d = Real.abs (v - real n)
    in
      if d > 0.5 orelse (Real.== (d, 0.5) andalso n mod 2 <> 0)
      then (if v < 0.0 then n - 1 else n + 1)
      else n
    end

  (* ---- introspection ---- *)

  fun depth ({ root, ... } : tree) =
    let
      fun go (Leaf _) = 0
        | go (Branch { left, right, ... }) = 1 + Int.max (go left, go right)
    in go root end

  fun numLeaves ({ root, ... } : tree) =
    let
      fun go (Leaf _) = 1
        | go (Branch { left, right, ... }) = go left + go right
    in go root end
end
