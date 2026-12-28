# Turn Root Visits into a Search Policy

Root visits summarize where search spent its effort. Temperature turns that evidence into a move distribution, while a supplied draw chooses one action from it. The same distribution can generate different actions on different turns.

## Temperature changes relative odds

Suppose two legal moves received two and four visits. At temperature $\tau=1$, their probabilities are one third and two thirds. At $\tau=0.5$, squaring the counts changes the ratio from $1:2$ to $1:4$. Higher positive temperatures soften preferences among visited moves.

When every legal count is zero, search has no preference to sharpen. Positive temperature then gives equal probability to each legal action. At exactly zero temperature the exercise uses a deterministic choice, with the lowest legal index winning a tie.

## Large powers can hide simple ratios

For positive counts, the log weight relative to the largest count $M$ is

$$
\frac{\log N_a-\log M}{\tau}.
$$

The numerator for a leading action is zero even when the temperature is tiny. Forming two enormous scaled logs first can lose that cancellation. Zero counts carry no mass when some move has a positive count.

## A draw on a boundary belongs to the next interval

For probabilities $(0.25,0,0.75)$ the first interval is $[0,0.25)$ and the third is $[0.25,1)$. A draw of exactly $0.25$ selects the third move. The middle interval has no width. Even tiny rounding errors can change a boundary choice, so at unit temperature the original count ratios are useful directly.

## Common mistakes to avoid

- **Using raw powers blindly.** Large counts at low temperatures can overflow.
- **Confusing zero with tiny temperature.** Tied leaders can share mass only in the positive-temperature case.
- **Using an inclusive upper bound.** A boundary draw would go to the wrong move.
- **Selecting a trailing zero.** Rounding the cumulative mass must never create a new eligible move.