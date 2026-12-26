# symbolic

Symbolic regression written in Crow, as PySR searches
(SymbolicRegression.jl): populations of equations evolve by tournament
selection with age regularisation, the mutations and crossover of PySR,
simulated annealing on the cost, constant optimisation and simplification
each iteration, and a hall of fame of the best equation at each
complexity. The Pareto front of what was found is a frame of complexity,
loss, score and equation, as PySR's `equations_`. The search is serial and
seeded: the same answer every run, in both `crow run -i` and `crow run`.

```
deps = map[symbolic = 'github.com/agncrow/pie/packages/symbolic@v0.1.0']
```

## The search

```
use symbolic.search

o = search.defaults[]
f = search.fit[x, y, o]        --- x: a row of features per sample; y: a target each
log[f.equations]               --- complexity, loss, score, equation
log[search.equation_at[f, 4]]  --- the front's equation of complexity 4
p = search.predict[f, x]       --- the best equation's prediction, by score
```

`Options[binary, unary, iterations, populations, population_size, cycles,
maxsize, parsimony, alpha, tournament_n, tournament_p,
optimize_probability, seed]`; `defaults[]` is `['+', '-', '*', '/']`,
`['sin', 'cos', 'exp']`, 20 iterations, 4 populations of 33, 60 cycles per
iteration, equations of 20 nodes at most, no parsimony, alpha 3.17, a
tournament of 15 won by its best with probability 0.982, constants
optimised with probability 0.14, seed 0. The operators: `+ - * / ^` and
`sin cos exp log sqrt abs square cube neg inv tanh`.

What cannot be used is an error of kind `'symbolic'`: to `fit`, no
samples, rows and targets of different numbers, a feature or a target
that is not a finite number, an operator there is none of; to `predict`,
rows of another number of features than the search had.

## The trees

`symbolic.expr` holds the expression trees: a tree is a list of nodes in
preorder — the root, then its first child's subtree, then its second's —
each a record of its operator, its constant, its feature and the size of
its subtree (`Node[op, value, feature, size]`), so a subtree is a slice
of the list. A tree is evaluated over a dataset with tensor operations,
printed as an equation, measured by node count, simplified by folding
constants, and changed by PySR's mutations — `mutate_constant`,
`mutate_operator`, `mutate_feature`, `swap_operands`, `append_random_op`,
`insert_random_op`, `delete_random_op`, `rotate`, `random_tree` — and
`crossover`, each a new tree.

## Against PySR

Every equation the search prints, read by sympy on the same data, has the
loss Crow reported (to 1e-15), and the scores and the best of a front are
those PySR's own functions give for it. The search itself is stochastic,
so the two find different equations from a seed and are compared on what
they recover. `compare.co` runs four known formulas at the budget PySR
was given for them: sixty samples each, eight seeds, 40 iterations of 8
populations of 33 with 100 cycles, equations of 14 nodes at most. The
samples and PySR's answers are in `reference/`, written by its
`reference.py` with PySR 2.6.2 over SymbolicRegression.jl 2.6.0
(2026-12-26; exact is a loss under 1e-12):

| formula | Crow | PySR |
|---|---|---|
| `2.5 x0² − sin(x1)` | exact in 7 of 8 | exact in 8 of 8 |
| Nguyen-1, `x³ + x² + x` | exact in 7 of 8 | exact in 8 of 8 |
| Nguyen-5, `sin(x²) cos(x) − 1` | median loss 5e-6, worst 3e-5 | exact in 1 of 8, median loss 9e-6, worst 6e-5 |
| Nguyen-7, `ln(x+1) + ln(x²+1)` | median loss 8e-6, worst 7e-5 | median loss 1e-5, worst 9e-5 |

A run took 15 s of processor time compiled and 0.6 s in PySR, on one busy
machine: Julia runs the evolution some twenty-five times faster. Four
short searches took 1.5 s interpreted and 0.5 s compiled. Crow's search
is the place to spend a compiled program's time, not the interpreter's.

Where the search is not PySR's:

- PySR weighs a complexity by how often it is met (`use_frequency`, on by
  default), so that no one size takes a population over; nothing does
  here. At a quarter of the budget PySR ended at a lone constant in 2 to
  4 of 48 searches for Nguyen-5 without it, and in none with it.
- `add` puts its operator in a leaf's place; PySR's puts it as often
  above the whole tree.
- A mutation that is not kept puts its parent back as the youngest
  member, as PySR does only with `skip_mutation_failures` off.
- A child over the size limit is dropped; PySR tries up to ten times for
  one within it.
- The constants' gradient is by central differences, and a step is
  shortened to the least of a parabola (a cubic in Julia's Optim).
- Migrants come from the whole hall of fame, PySR's from its Pareto
  front, and none pass from one population to another.

`crow run packages/symbolic/compare.co packages/symbolic/reference`
prints a line for each run and the counts for each formula; two numbers
after the folder run some of the seeds (`0 1`, the first alone).
