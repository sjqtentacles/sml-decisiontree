(* decisiontree.sig

   A small, pure CART (Classification And Regression Tree) toolkit: binary
   decision trees grown greedily over numeric features. Each sample is a
   `real list` of feature values; a classification label is an `int`, a
   regression target is a `real`. Trees are fit with a maximum depth and a
   minimum node size, then used to predict on new samples.

   Everything is built on Basis-library `real`/`int` values threaded through
   pure helpers, so the structure is deterministic and behaves identically
   under MLton and Poly/ML. There is no FFI, no wall-clock, no ambient
   randomness, and no threads: fitting the same dataset with the same
   hyper-parameters always yields the same tree, and every prediction is
   reproducible across runs, machines, and compilers.

   Splitting (standard CART):
     - At each node the learner scans every feature. For a feature, the
       candidate thresholds are the midpoints of the *sorted unique* values
       that feature takes among the node's samples (or, where rounding or an
       infinite value leaves no such midpoint, the lower of the two). A
       candidate split sends a sample left iff its feature value is
       `<= threshold`.
     - The chosen split minimises the weighted average child impurity, where
       impurity is Gini (default) or entropy for classification and variance
       for regression.
     - Determinism: ties in the best-split score are broken by lowest feature
       index, then by lowest threshold. Gini scores are compared exactly;
       entropy and variance scores closer than 1e-12 of the node's own
       impurity count as tied. With no usable split (all candidate
       splits leave one child empty, or the node is pure) the node becomes a
       leaf.

   Stopping: a node becomes a leaf when its depth reaches `maxDepth`, when it
   holds fewer than `minSplit` samples, when it is pure, or when no split
   separates the samples. A classification leaf predicts the *plurality* class
   (ties broken by lowest class label); a regression leaf predicts the mean of
   its targets.

   Real comparisons are exact arithmetic on `real`; callers comparing
   predictions should use a tolerance rather than string equality, because
   `Real.toString` differs across compilers. *)

signature DECISION_TREE =
sig
  (* A fitted tree. Abstract: build it with `fitClassifier`/`fitRegressor`
     and consume it with `predict`/`predictClass`/`depth`. *)
  type tree

  (* Hyper-parameters shared by both learners:
       maxDepth - the root is depth 0; a node at depth `maxDepth` is a leaf.
       minSplit - a node with fewer than `minSplit` samples is a leaf. *)
  type params = { maxDepth : int, minSplit : int }

  (* Raised when a dataset is empty, or when the feature rows are ragged
     (different lengths), when the feature/label counts disagree, when a
     feature is NaN, or when a regression target is NaN or infinite. Also
     raised by `predict`/`predictClass` when the sample does not have as many
     features as the training rows, and by `gini`/`entropy` on a negative
     count. *)
  exception InvalidData of string

  (* ---- impurity helpers (exposed; pure) ---- *)

  (* `gini counts` and `entropy counts` take the per-class counts at a node
     (any order; zeros allowed) and return the impurity in nats for entropy,
     and the Gini index in [0, 1). Empty/zero-total input is impurity 0.0;
     a negative count raises `InvalidData`. *)
  val gini    : int list -> real
  val entropy : int list -> real

  (* `variance xs` is the population variance (divide by n) of `xs`; the
     impurity used for regression. Empty input is 0.0. *)
  val variance : real list -> real

  (* ---- fitting ---- *)

  (* The impurity criterion for classification. *)
  datatype criterion = Gini | Entropy

  (* `fitClassifier params {features, labels}` grows a classification tree.
     `features` is one `real list` per sample (all the same length, the
     feature dimension); `labels` is the matching list of integer classes.
     Uses the Gini criterion. *)
  val fitClassifier :
        params -> { features : real list list, labels : int list } -> tree

  (* As `fitClassifier`, but with an explicit impurity criterion. *)
  val fitClassifierWith :
        criterion -> params
          -> { features : real list list, labels : int list } -> tree

  (* `fitRegressor params {features, targets}` grows a regression tree
     minimising child variance; leaves predict the mean target. *)
  val fitRegressor :
        params -> { features : real list list, targets : real list } -> tree

  (* ---- prediction ---- *)

  (* `predict t x` is the tree's output for the sample `x`: the predicted
     class as a `real` (for a classifier) or the predicted value (for a
     regressor). *)
  val predict : tree -> real list -> real

  (* `predictClass t x` is `predict` rounded to the nearest integer (an exact
     half to the even one); intended for classifiers, where leaves store
     integer class labels exactly. *)
  val predictClass : tree -> real list -> int

  (* ---- introspection ---- *)

  (* The depth of the deepest leaf; a single-leaf tree has depth 0. *)
  val depth : tree -> int

  (* The number of leaf nodes in the tree (>= 1). *)
  val numLeaves : tree -> int
end
