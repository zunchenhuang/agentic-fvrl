# A real episode, annotated: `lower_bound`

One unedited evaluation episode of the final GRPO model (Qwen3-8B + SFT + 30
GRPO steps, own loop), from `runs/grpo/grpo-c-v1/eval/step-0030.jsonl`. It
was picked as the shortest solved episode that contains a failed check, so it
shows the whole loop: a plausible but incomplete invariant, a precise verifier
failure, a reasoned fix, and a full proof. The model's prose is shortened where
marked (`[...]`) and lightly reformatted (bullet points joined into sentences);
its code, the tool calls and all verifier output are verbatim.

**Outcome:** solved, task score 1.0, 6 tool calls, 3 verifier runs
(RL reward 0.5 · 1.0 + 0.5 · 1 − 0.01 · 3 = 0.97).

## The task

`lower_bound` is binary search: in a sorted array, return the first index
whose element is not less than `v`. The code is given and correct; what is
missing are the **loop annotations** that let a deductive verifier prove it.
The contract lives in `lower_bound.h`, which the agent may read but not change:

```c
/*@
  requires   valid:       \valid_read(a + (0..n-1));
  requires   increasing:  Increasing(a, n);
  ...
  assigns                 \nothing;

  ensures    result:      0 <= \result <= n;
  ensures    left:        StrictUpperBound(a, 0, \result, v);   // a[i] <  v for 0 <= i < result
  ensures    right:       LowerBound(a, \result, n, v);         // v <= a[i] for result <= i < n
*/
size_type lower_bound(const value_type* a, size_type n, value_type v);
```

The two predicates come from the frozen `ArrayBounds.acsl`; the comments give
their definitions. The task message (not shown in full) lists the files, the
budget (20 tool calls, 8 verifier runs, 30 minutes), the one editable region,
and short ACSL syntax notes.

## Turn 1: a first invariant (only half of what is needed)

> I need to add loop annotations [...] The loop invariant should capture that
> `left` and `right` are valid indices (0 <= left <= right <= n). The invariant
> should also capture that all elements before `left` are less than `v`. The loop
> assigns `left` and `right`. The variant should be `right - left`.

```c
  /*@ loop invariant 0 <= left <= right <= n;
      loop invariant \forall integer k; 0 <= k < left ==> a[k] < v;
      loop assigns left, right;
      loop variant right - left; */
  while (left < right) {
```

```
[write_region] Region 'impl' updated (24 lines).
Next: call `check` to see what the verifier says about this version.
```

The gate runs after every edit. It found nothing to object to: the contract is
untouched, there are no new `#include`s, and only loop annotations were added.
Had the model added its own `ensures` (a shortcut it attempted early in
training), the reply would have carried a warning that the submission scores 0.

## Turn 2: Eva, no runtime errors

```
[check]
[eva] OK: no alarms
```

Eva (abstract interpretation) does not use the invariants at all. It runs the
function on every array of length 0 to 8 with unknown contents, through a
generated driver that analyses each length separately, and proves that no
execution reads out of bounds (`a[middle]`) or hits any other undefined
behaviour. That holds whatever the annotations say.

## Turn 3: WP, one goal left

```
[check]
[wp] FAILED: proved 24/25 goals
unproved: Timeout: typed_lower_bound_ensures_right
```

WP turns the annotated function into 25 proof obligations and hands each to
Alt-Ergo and cvc5. Everything goes through except **`ensures right`**: the
promise that every element from the result to the end is at least `v`.

The reason is in turn 1. When the loop ends, WP knows only the invariant and
`left == right`. The invariant says something about elements *before* `left`,
nothing about elements *after* it, so the postcondition does not follow. For
an under-specified invariant like this, solvers rarely report "false"; they
search until the time limit. A **timeout on a postcondition** usually means
"not provable from what you told me", not "too slow".

## Turn 4: reading the failure, finding the missing half

The model's reasoning is long and doubles back on itself; the turning points:

> The WP verifier failed to prove one goal: `typed_lower_bound_ensures_right`.
> [...] the current loop invariant only ensures `a[k] < v` for `k < left`.
> [...] maybe I should split the invariant into two parts:
> `\forall integer k; 0 <= k < left ==> a[k] < v` and
> `\forall integer k; right <= k < n ==> a[k] >= v`.
> But I can't have both since `right` is not necessarily `n`. Wait, [...]
> the invariant should be: `left <= right`, `a[k] < v` for all `k` in `[0, left)`,
> `a[k] >= v` for all `k` in `[right, n)`. This would ensure that the search
> space is valid and that the loop maintains these properties.

It briefly rejects the right idea and then argues its way back to it. The
added line states what binary search actually maintains: everything left of
the window is too small, everything right of it is large enough.

```c
  /*@ loop invariant 0 <= left <= right <= n;
      loop invariant \forall integer k; 0 <= k < left ==> a[k] < v;
      loop invariant \forall integer k; right <= k < n ==> a[k] >= v;
      loop assigns left, right;
      loop variant right - left; */
```

## Turn 5: WP, everything proved

```
[check]
[wp] OK: proved 28/28 goals
```

The new invariant adds proof obligations (it must hold on entry and be
preserved by each iteration), and all of them go through. Two details make the
preservation proof work, and neither is spelled out by the model:

- **Sortedness comes from the precondition.** When the loop sets
  `right = middle` because `a[middle] >= v`, the provers must show
  `v <= a[k]` for every `k` from `middle` to the old `right`. That follows from
  `Increasing(a, n)` in the contract, which still holds inside the loop
  because of the next point.
- **`loop assigns left, right`** tells WP the loop changes nothing else, in
  particular not the array, so facts about `a` from before the loop stay valid.
  Without it, WP would have to assume the array may have changed.

At the loop's exit, `left == right`, and the two quantified invariants become
exactly `ensures left` and `ensures right`.

## Turn 6: submit, and the final check

```
[submit] Submitted.
```

Submitting does not trust the model's last check. The reward is computed by
running the gate again on the submitted file (frozen contract, allowed
annotations only) and then every verifier from scratch: Eva clean, WP 28/28,
task score 1.0.

## How this compares with the reference

The invariants the model ended with are the ones in *ACSL by Example's* own
solution, written out with `\forall` instead of the library's predicates:

```c
    loop invariant bound:  0 <= left <= right <= n;
    loop invariant left:   StrictUpperBound(a, 0,  left, v);
    loop invariant right:  LowerBound(a, right, n, v);
```

That is reassuring and a caveat at once. Reassuring because it is the
canonical invariant. A caveat because *ACSL by Example* is public, so
an 8B model may have seen it during pre-training. What the episode does show
is the part a benchmark answer key cannot: an incomplete first attempt, a
failure report naming the exact clause, and a fix aimed at that clause.
Before SFT and RL, the base model rarely got this far: most of its checks
stopped at syntax errors, from annotations placed inside the loop body or the
task's ACSL example copied in verbatim.
