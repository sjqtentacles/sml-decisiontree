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

  type tree = node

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

  fun sumInt xs = List.foldl (fn (a, b) => a + b) 0 xs

  fun gini counts =
    let
      val total = sumInt counts
    in
      if total <= 0 then 0.0
      else
        let
          val t = real total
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
      val total = sumInt counts
    in
      if total <= 0 then 0.0
      else
        let
          val t = real total
        in
          List.foldl
            (fn (c, acc) =>
               if c <= 0 then acc
               else let val p = real c / t in acc - p * Math.ln p end)
            0.0 counts
        end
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
          else dim
        end
    end

  (* A sample carries its feature vector and a target real. For classifiers we
     also keep the integer label so a leaf can vote; we encode it alongside. *)
  type sample = { x : real vector, y : real, lbl : int }

  fun featOf ({ x, ... } : sample) i = Vector.sub (x, i)

  (* ---- generic split search ----

     `impurityOf samples` is the node impurity used to score a candidate
     split (weighted child impurity). We pick the split minimising the
     weighted child impurity, breaking ties by lowest feature index then
     lowest threshold. Returns NONE when no split puts samples on both
     sides. *)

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
      fun midpoints (a :: b :: rest) = ((a + b) / 2.0) :: midpoints (b :: rest)
        | midpoints _ = []
    in
      midpoints us
    end

  fun partitionBy (samples, i, thr) =
    List.partition (fn s => featOf s i <= thr) samples

  (* Find the best (feature, threshold). `impurity` maps a sample list to its
     impurity. Lower weighted child impurity is better; ties broken by lowest
     feature index then lowest threshold (we scan in that order and only
     replace on a strict improvement). *)
  fun bestSplit impurity (samples, dim) =
    let
      val n = List.length samples
      val nReal = real n
      fun scoreOf left right =
        let
          val nl = List.length left
          val nr = List.length right
        in
          (real nl * impurity left + real nr * impurity right) / nReal
        end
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
                    val sc = scoreOf left right
                    val best' =
                      case best of
                          NONE => SOME (sc, i, thr, left, right)
                        | SOME (bsc, _, _, _, _) =>
                            if sc < bsc then SOME (sc, i, thr, left, right)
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
     `impurity samples`   -> node impurity for scoring.
     `isPure samples`     -> true when no split can help (all one class /
                             zero variance). *)
  fun grow { leafValue, impurity, isPure } (params : params) =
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
            case bestSplit impurity (samples, vecDim samples) of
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

  fun classImpurity crit samples =
    let
      val counts = List.map #2 (classCounts samples)
    in
      case crit of Gini => gini counts | Entropy => entropy counts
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
      val _ = validate (features, List.length labels)
      val samples = mkSamplesClass (features, labels)
    in
      grow { leafValue = fn ss => real (pluralityLabel ss),
             impurity = classImpurity crit,
             isPure = classIsPure }
           params (samples, 0)
    end

  fun fitClassifier params data = fitClassifierWith Gini params data

  (* ---- regression ---- *)

  fun targetsOf samples = List.map (fn (s : sample) => #y s) samples

  fun regImpurity samples = variance (targetsOf samples)

  fun regIsPure samples =
    Real.== (variance (targetsOf samples), 0.0)

  fun mkSamplesReg (features, targets) =
    ListPair.map
      (fn (row, t) => { x = Vector.fromList row, y = t, lbl = 0 })
      (features, targets)

  fun fitRegressor params { features, targets } =
    let
      val _ = validate (features, List.length targets)
      val samples = mkSamplesReg (features, targets)
    in
      grow { leafValue = fn ss => mean (targetsOf ss),
             impurity = regImpurity,
             isPure = regIsPure }
           params (samples, 0)
    end

  (* ---- prediction ---- *)

  fun predict tree x =
    let
      val v = Vector.fromList x
      fun walk (Leaf value) = value
        | walk (Branch { feature, threshold, left, right, ... }) =
            if Vector.sub (v, feature) <= threshold then walk left
            else walk right
    in
      walk tree
    end

  fun predictClass tree x = Real.round (predict tree x)

  (* ---- introspection ---- *)

  fun depth (Leaf _) = 0
    | depth (Branch { left, right, ... }) = 1 + Int.max (depth left, depth right)

  fun numLeaves (Leaf _) = 1
    | numLeaves (Branch { left, right, ... }) = numLeaves left + numLeaves right
end
