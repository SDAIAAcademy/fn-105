# Worked sheet · Lab 1.1 · Twelve tickets by hand

Name: ........................................  AI-off: pencil and paper only for parts 1 and 2.

## The twelve tickets

| ticket | age_years | prior_visits | second_visit | repair_minutes |
|---|---|---|---|---|
| T01 | 1 | 0 | 0 | 35 |
| T02 | 2 | 1 | 0 | 40 |
| T03 | 2 | 0 | 0 | 30 |
| T04 | 3 | 1 | 0 | 45 |
| T05 | 4 | 0 | 0 | 50 |
| T06 | 5 | 2 | 1 | 60 |
| T07 | 6 | 1 | 0 | 55 |
| T08 | 7 | 3 | 1 | 75 |
| T09 | 8 | 1 | 1 | 70 |
| T10 | 9 | 2 | 1 | 85 |
| T11 | 10 | 0 | 0 | 80 |
| T12 | 11 | 3 | 1 | 95 |

## Part 1 · Nearest neighbour

Squared distance = (age difference)² + (visits difference)². Write the closest ticket, its distance and the label
the rule gives.

| New ticket | age_years | prior_visits | Closest ticket | Squared distance | Predicted label |
|---|---|---|---|---|---|
| N1 | 1 | 1 | | | |
| N2 | 4 | 2 | | | |
| N3 | 5 | 0 | | | |

## Part 2 · The loss of two lines on tickets T01 to T06

Line A: minutes = 30 + 5 × age_years. Line B: minutes = 25 + 6 × age_years.

| ticket | minutes | A predicts | A error² | B predicts | B error² |
|---|---|---|---|---|---|
| T01 | 35 | | | | |
| T02 | 40 | | | | |
| T03 | 30 | | | | |
| T04 | 45 | | | | |
| T05 | 50 | | | | |
| T06 | 60 | | | | |
| | | mean: | | mean: | |

## Part 3 · Two sentences

Why was 100% on the twelve tickets certain before anyone looked? Which score should the dispatch lead expect on
next week's tickets?

............................................................................................................

............................................................................................................

## Rubric (trainer)

| | 2 | 1 | 0 |
|---|---|---|---|
| Nearest neighbour | three labels right, distances shown | two labels right | fewer |
| Losses | both within 0.1 of 20.8 and 17.3 | one right, or a slip in the average | neither |
| Explanation | says each ticket matches itself and that new tickets are the fair test | one of the two | neither |
