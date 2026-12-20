# Numerical Analysis

Status: provisional policy for the first forward kernels. Measured errors for
every accepted kernel and shape go into the README and results CSV. A tolerance
may be narrowed only with an error argument, never merely because a test
passes.

## Definition

For a row with logits x[0..C-1] and label y:

    loss = log(sum_j exp(x[j])) - x[y]

The CPU oracle computes this in double precision. The GPU kernels accept
float32 logits and produce float32 row losses. The host computes the mean of
valid row losses in double precision.

The GPU kernels never receive non-finite logits: the host boundary rejects NaN,
+Inf and -Inf before upload. This is a deliberate input contract, not an
assumption that the hardware will ignore the problem.

## Float32 error allowance

Let:

- u = 2^-24 = 5.960464477539063e-08 (float32 unit roundoff, round-to-nearest);
- S = number of elements serially accumulated by one thread in a row;
- L = number of tree-reduction levels for the block.

For the first variants:

| Variant | Threads per row | S | L |
| --- | --- | --- | --- |
| naive | 1 | column_count | 0 |
| block_two_pass | 256 | ceil(column_count / 256) | 8 |
| block_online | 256 | ceil(column_count / 256) | 8 |

The test oracle and the CLI verification use:

    absolute_allowance = 2 * u * (S + L + 16) + 1.0e-6
    combined_allowance = absolute_allowance + 4 * u * abs(reference_loss)

The term `S + L` follows the standard float32 summation bound for a serial
chain of S terms followed by an L-level reduction tree. The factor of two is a
safety factor for the online update, where a new maximum rescales the running
sum. The overhead of 16 accounts for intermediate subtractions and additions,
and 1.0e-6 covers device exp/log library error for these magnitudes. The final
term covers the subtraction of the target logit and the final representation of
the loss. This is an engineering bound for catching semantic defects, not a
formal worst-case proof for every finite float32 input.

Examples:

| Variant | column_count | Absolute allowance |
| --- | --- | --- |
| block_online | 32000 | 1.876e-05 |
| block_online | 128256 | 6.358e-05 |
| naive | 32000 | 3.818e-03 |
| naive | 128256 | 1.529e-02 |

The larger naive allowance is a consequence of its long serial reduction, not a
reason to ignore naive correctness. A wrong target index, wrong normalization
or forgotten row produces errors many orders of magnitude larger than this
allowance.

## What is tested

- Each variant against the double-precision oracle for every checked shape and
  label pattern.
- Every valid row, not only the mean, and the final double-precision host mean.
- Ignored rows: their output value must be exactly 0.0 and they must not enter
  the mean.
- Finite edge cases: uniform logits, large positive and negative offsets,
  single-column rows, -0.0, and subnormal float32 values.
- Rejected cases: NaN, +Inf and -Inf logits; out-of-range labels; wrong sizes;
  and zero valid rows.
- The reported maximum absolute error for each variant and shape. The policy
  bound is not used as a substitute for reporting the measured error.

## Still open

- Measured errors on the remote GPU for all representative shapes.
- A tighter account of the online rescaling term if the measured margin is large
  enough to support a tighter stated bound.
- An allowance for the future split-row variant, which changes S and adds a
  combination pass.
- Whether the final host verification should also check row losses or only the
  mean; the current plan checks both.
