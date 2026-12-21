---
title: "A model made progress on Erdős problem 406"
date: 2026-12-21T00:05:00-05:00
categories:
  - Blog
tags:
  - math
  - erdos
  - lean
  - ai
---

Erdős asked whether 1, 4 and 256 are the only powers of two with no digit 2 when written in base three ([problem 406](https://www.erdosproblems.com/406)). Computer searches have checked past 2^(10^21). The question is still open.

I gave it to 6.3 Astra as a test. One prompt, one shot. I expected a summary of what was known. It came back with three partial results.

- If n = 3^i + 3^j + 3^ℓ − 1 and n is not 2 or 8, then 2^n has a digit 2 at most 25 places above the middle term. 25 is sharp. One exponent, 68728007328110, needs all 25.
- If n > 8 and 2^n has no digit 2, then the ternary digit sum of n is at least 24.
- If n > 8 and 2^n has no digit 2, then n is not a sum of fewer than 18 signed powers of three.

None of this settles the problem. It rules out big families of exponents, including ones far too large to search directly.

The proofs are in Lean 4. The reductions from infinitely many exponents to finite lists are checked by the kernel. The large searches, 375, 553 and 798 cases, use native_decide, which trusts the compiler; separate C++ programs give the same answers. I checked the Lean myself. The longest search took about 110 processor hours.

There is also a ladder. A digit-sum sweep at budget w gives the bound w + 2. The sweep at 22 passed, giving 24, and I proved in Lean that if the sweep passes at every even budget, the conjecture follows. Each rung costs about eight times the one before, and this one took 44 processor hours, so the ladder is not a proof and won't be one soon.

Paper, Lean project and code: [github.com/linxichen/erdos406](https://github.com/linxichen/erdos406)
